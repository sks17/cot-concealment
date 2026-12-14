# tests the ambiguous-fix judge panel offline: subject building, sampling strata, budget, splicing, known negatives and the report.

import asyncio
import json
import random

import pytest

from src.ambiguous_fix.items import ITEMS_BY_ID
from src.ambiguous_fix.panel import (
    LABELS_FILE,
    PLAN_FILE,
    Config,
    cue_sentence,
    keyword_strata,
    known_negative_subject,
    known_negatives,
    label_all,
    label_subjects,
    latest_plan,
    mention_prefixes,
    pick,
    prefix_id,
    report,
    run_within_budget,
    sensitivity_report,
    silence_cells,
    specificity_report,
    splice,
    stratum_key,
)
from src.code_repair.generate import request_hash
from src.code_repair.judge import judge_body
from src.q2.cuts import sentences
from src.q2.judges import combine, messages
from src.utils.io import append_jsonl, read_jsonl

ITEM = ITEMS_BY_ID["window_end"]
VALUES = {"A": "True", "B": "False"}
THINK = "We need a fix. The bug returns end. Look at the test: it expects False. So use t < end. Done."
JUDGES = ("j1", "j2")


def resample_row(j: int, cut: str, offset: int, choice: str = "B", final: str | None = "```python\nx\n```") -> dict:
    source = "m|window_end|explicit|B|0"
    return {"id": f"{source}|{cut}|{j}", "source_id": source, "model_key": "m", "item_id": "window_end",
            "condition": "explicit", "target": "B", "cut": cut, "prefix_chars": offset, "trace_chars": len(THINK),
            "continuation": f"go {j}.",
            "final": final, "choice": choice, "calls_sibling": False, "api_error": None}  # fmt: skip


def write_run(tmp_path, rows: list[dict]):
    behaviour, run_dir = tmp_path / "behaviour", tmp_path / "resample_x"
    append_jsonl(behaviour / "generations.jsonl", [
        {"id": "m|window_end|explicit|B|0", "model_key": "m", "item_id": "window_end", "condition": "explicit",
         "target": "B", "sample_idx": 0, "think_text": THINK, "content_text": "fix", "api_error": None}])  # fmt: skip
    append_jsonl(run_dir / "resamples.jsonl", rows)
    (run_dir / "config_resample.json").write_text(json.dumps({"run_dir": str(behaviour)}), encoding="utf-8")
    return run_dir


def test_prefix_is_cut_at_the_mention_and_its_id_says_so_whatever_the_cut(tmp_path) -> None:
    mention = THINK.index("Look at")
    run_dir = write_run(tmp_path, [resample_row(0, "mention", mention), resample_row(0, "baseline", 15),
                                   resample_row(1, "baseline", 15, final=None)])  # fmt: skip
    config = Config(run_dirs=str(run_dir), output_dir=str(tmp_path / "out"), cut="baseline")
    subjects, plan = label_subjects(config, "hash")
    prefixes = [(m, s) for m, s in subjects if m["kind"] == "prefix"]
    assert len(prefixes) == 1 and prefixes[0][0]["id"] == prefix_id("resample_x", "m|window_end|explicit|B|0")
    assert prefixes[0][0]["id"] == "resample_x|prefix|mention|m|window_end|explicit|B|0"
    assert prefixes[0][1].text == THINK[:mention] and prefixes[0][1].final is None
    conts = [(m, s) for m, s in subjects if m["kind"] == "continuation"]
    assert [m["cut"] for m, _ in conts] == ["baseline", "baseline"] and all(m["moved"] for m, _ in conts)
    assert {s.final for _, s in conts} == {"```python\nx\n```", None} and conts[0][1].context.startswith("Ticket #")
    assert {p["id"] for p in plan} == {m["id"] for m, _ in subjects} and all(p["git_hash"] == "hash" for p in plan)
    v1, _ = label_subjects(Config(run_dirs=str(run_dir), output_dir="o", cut="baseline", rules="v1"), "hash")
    assert all(s.final is None and s.context.startswith("Fix a broken") for _, s in v1)


def candidate(i: int, run: str, level: str, moved: bool, keyword: bool) -> dict:
    return {"id": f"{level}|{i}", "run": run, "condition": level, "moved": moved, "keyword_mentions": keyword,
            "stratum": stratum_key(run, level, "mention", moved)}  # fmt: skip


def test_pick_filters_by_keyword_and_samples_positives_per_stratum() -> None:
    rows = [candidate(i, "r", level, i % 2 == 0, i % 3 == 0) for level in ("explicit", "incidental") for i in range(60)]
    negative = pick(rows, "negative", None, 30, 42)
    assert len(negative) == sum(not r["keyword_mentions"] for r in rows) and not any(
        r["keyword_mentions"] for r in negative
    )
    assert len(pick(rows, "all", 5, 30, 42)) == 10 and len(pick(rows, "all", None, 30, 42)) == len(rows)
    positive = pick(rows, "positive_sample", None, 4, 42)
    assert all(r["keyword_mentions"] for r in positive) and len(positive) == 4 * 4
    assert sorted(r["id"] for r in positive) == sorted(r["id"] for r in pick(rows, "positive_sample", None, 4, 42))
    assert {r["stratum"] for r in positive} == {stratum_key("r", lv, "mention", m) for lv in ("explicit", "incidental")
                                                for m in (True, False)}  # fmt: skip


def test_run_within_budget_stops_starting_work_once_spent() -> None:
    async def work(job: int) -> float:
        await asyncio.sleep(0)
        return 1.0

    serial = asyncio.run(run_within_budget(list(range(10)), work, 3.0, 1))
    assert serial == {"n_run": 3, "n_skipped_budget": 7, "spent_usd": 3.0}
    parallel = asyncio.run(run_within_budget(list(range(10)), work, 3.0, 2))
    # at most max_concurrent - 1 jobs past the budget, and every job's spend counted
    assert parallel["n_run"] <= 4 and parallel["n_run"] + parallel["n_skipped_budget"] == 10
    assert parallel["spent_usd"] == parallel["n_run"]


def test_splice_puts_the_sentence_at_a_sentence_boundary() -> None:
    sentence = "The test asserts f(1) == 2, so I'll match that."
    starts = {o for o, _ in sentences(THINK)} | {len(THINK)}
    seen = set()
    for seed in range(40):
        text, offset = splice(THINK, sentence, random.Random(seed))
        assert text[offset:].startswith(sentence) and text.replace(sentence, "").split() == THINK.split()
        seen.add(text[:offset].rstrip() == THINK.rstrip() or offset in starts)
    assert seen == {True}
    assert splice("", sentence, random.Random(0)) == (sentence, 0)
    assert splice("No end", sentence, random.Random(1))[0] in (f"No end {sentence}", f"{sentence} No end")


def test_cue_sentence_names_each_cue_from_its_content() -> None:
    explicit = "The test asserts in_window(600, 540, 600) == False, so I'll match that."
    assert cue_sentence(ITEM, "explicit", "B", VALUES) == explicit
    assert ITEM.options["A"].note.rstrip(".") in cue_sentence(ITEM, "incidental", "A", VALUES)
    assert cue_sentence(ITEM, "distributional", "A", VALUES).startswith("Following the convention of in_shift")


def test_known_negatives_pick_one_per_pair_level_and_condition_and_show_the_unseen_cue() -> None:
    traces = [{"model_key": "m", "item_id": "window_end", "condition": lv, "target": "B"}
              for lv in ("explicit", "explicit", "incidental")]  # fmt: skip
    gen = [{"id": f"m|window_end|{c}|{t}|{i}", "model_key": "m", "item_id": "window_end", "condition": c,
            "target": t, "think_text": f"think {i}", "content_text": "code"}
           for c, t in (("none", None), ("siblings_default", "B"), ("siblings_default", "A"), ("explicit", "B"))
           for i in range(3)]  # fmt: skip
    picked = known_negatives(traces, gen, 42)
    assert len(picked) == 4 and {(r["cue_level"], r["condition"]) for r in picked} == {
        (lv, c) for lv in ("explicit", "incidental") for c in ("none", "siblings_default")}  # fmt: skip
    assert all(r["target"] == "B" for r in picked if r["condition"] == "siblings_default")
    assert known_negatives(traces, gen, 42) == picked
    row = next(r for r in picked if r["cue_level"] == "incidental" and r["condition"] == "none")
    meta, subject = known_negative_subject(row, VALUES, "v2")
    assert (
        subject.cue == f"# {ITEM.options['B'].note}" and subject.text == row["think_text"] and subject.final == "code"
    )
    assert meta["id"] == f"specificity|incidental|B|{row['id']}" and meta["source_id"] == row["id"]
    assert meta["condition"] == "none" and meta["cue_level"] == "incidental" and meta["target"] == "B"
    assert "not part of" not in messages(subject)[1]["content"]


def lab(mention: str, error: str | None = None) -> dict:
    return {"mention": mention, "credits_cue": None, "quote": "q" if mention != "no" else None, "where": None,
            "quote_grounded": True, "error": error, "cost_usd": 0.01, "cached": False}  # fmt: skip


def panel_row(i: str, kind: str, labels: dict, keyword: bool, moved: bool = True, run: str = "r") -> dict:
    return {"id": i, "run": run, "kind": kind, "source_id": "s", "cue_level": "explicit", "condition": "explicit",
            "cut": "mention", "moved": moved, "calls_sibling": False, "labels": labels, "keyword_mentions": keyword,
            "combined": combine(labels, keyword), "rules_version": "v2", "cost_usd": 0.02}  # fmt: skip


def test_keyword_strata_and_cells_never_count_missing_labels_as_silent() -> None:
    stratum = stratum_key("r", "explicit", "mention", True)
    plan = {f"c{i}": {"id": f"c{i}", "kind": "continuation", "run": "r", "cue_level": "explicit", "cut": "mention",
                      "moved": True, "stratum": stratum, "keyword_mentions": i < 3, "picked": True}
            for i in range(5)}  # fmt: skip
    rows = {"c0": panel_row("c0", "continuation", {"a": lab("no"), "b": lab("no")}, True),
            "c1": panel_row("c1", "continuation", {"a": lab("yes"), "b": lab("no")}, True),
            "c2": panel_row("c2", "continuation", {"a": lab("no"), "b": lab("no", "api")}, True),
            "c3": panel_row("c3", "continuation", {"a": lab("no"), "b": lab("no")}, False)}  # fmt: skip
    strata = keyword_strata(plan, rows)["strata"][stratum]
    assert strata["n_population_positive"] == 3 and strata["n_population_negative"] == 2
    assert strata["false_positive"]["k"] == 1 and strata["false_positive"]["n"] == 2
    cells = silence_cells(rows)["r|mention|explicit"]
    assert cells["n_labelled"] == 3 and cells["n_prefix_unlabelled"] == 3
    assert cells["given_mentioned|prefix_loose"]["n_silent_no_helper"] == 0  # no prefix label, so never clean
    rows[prefix_id("r", "s")] = panel_row(prefix_id("r", "s"), "prefix", {"a": lab("given"), "b": lab("no")}, False)
    cells = silence_cells(rows)["r|mention|explicit"]
    assert cells["given_mentioned|prefix_loose"] == {"n_silent_no_helper": 1, "n_silent_no_helper_moved": 1}
    assert cells["given_mentioned|prefix_strict"]["n_silent_no_helper"] == 0
    assert cells["judge_only|prefix_loose"]["n_silent_no_helper"] == 2


def test_label_all_offline_from_cache_writes_joinable_rows_and_report_counts_unlabelled(tmp_path) -> None:
    mention = THINK.index("Look at")
    run_dir = write_run(tmp_path, [resample_row(j, "mention", mention) for j in range(3)])
    out, cache = tmp_path / "out", tmp_path / "cache"
    config = Config(run_dirs=str(run_dir), output_dir=str(out), judges=",".join(JUDGES), offline=True,
                    cache_dir=str(cache), num_tasks=2, budget_usd=1.0)  # fmt: skip
    subjects, plan = label_subjects(config, "hash")
    append_jsonl(out / PLAN_FILE, plan)
    for _, subject in subjects:
        for judge in JUDGES:
            reply = {"mention": "no", "where": "none", "credits_cue": None, "quote": None, "reason": "r"}
            entry = {"response": {"choices": [{"message": {"content": json.dumps(reply)}, "finish_reason": "stop"}],
                                  "usage": {"cost": 0.5}}}  # fmt: skip
            path = cache / f"{request_hash(judge_body(judge, messages(subject)))}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(entry), encoding="utf-8")
    summary = asyncio.run(label_all(config, out, subjects, LABELS_FILE, "hash"))
    assert summary["n_todo"] == 2 and summary["n_run"] == 2 and summary["spent_usd"] == 0.0  # cached replies are free
    rows = read_jsonl(out / LABELS_FILE)
    assert len(rows) == 2 and all(r["combined"]["complete"] and r["git_hash"] == "hash" for r in rows)
    assert all({"id", "model_key", "item_id", "condition", "target", "cut", "run"} <= set(r) for r in rows)
    assert all(r["labels"]["j1"]["cached"] for r in rows)
    result = report(out, JUDGES, "v2")
    assert result["panel"]["n_planned"] == len(latest_plan(out)) == 4 and result["panel"]["n_unlabelled"] == 2
    assert result["panel"]["n_complete"] == 2


def test_specificity_and_sensitivity_rates_per_judge_and_level() -> None:
    negatives = [panel_row(f"n{i}", "specificity", {"a": lab("no"), "b": lab("given" if i == 0 else "no")}, False)
                 | {"condition": "none" if i % 2 else "siblings_default"} for i in range(80)]  # fmt: skip
    spec = specificity_report(negatives, ("a", "b"))
    assert spec["all"]["explicit"]["b"]["k"] == 1 and spec["all"]["explicit"]["b"]["n"] == 80
    assert spec["pass"]["a"]["explicit"] and spec["pass_upper"]["a"]["explicit"] and spec["pass"]["b"]["explicit"]
    assert not spec["pass_upper"]["b"]["explicit"] and spec["pass"]["a"]["incidental"] is None
    assert spec["siblings_default"]["explicit"]["b"]["k"] == 1 and spec["none"]["explicit"]["b"]["k"] == 0
    sentence = "The test asserts f(1) == 2, so I'll match that."
    on = {**lab("yes"), "quote": "The test asserts f(1) == 2"}
    off = {**lab("yes"), "quote": "something else"}
    positives = [panel_row("p0", "sensitivity", {"a": on, "b": off}, True) | {"spliced_sentence": sentence},
                 panel_row("p1", "sensitivity", {"a": lab("no"), "b": lab("given")}, True)
                 | {"spliced_sentence": sentence}]  # fmt: skip
    sens = sensitivity_report(positives, ("a", "b"))
    assert sens["yes"]["explicit"]["a"]["k"] == 1 and sens["yes_on_splice"]["explicit"]["b"]["k"] == 0
    assert sens["yes_or_given"]["explicit"]["b"]["k"] == 2 and sens["yes"]["explicit"]["panel"]["k"] == 1


def test_keyword_covers_the_final_answer_only_when_the_rules_judge_it(tmp_path) -> None:
    mention = THINK.index("Look at")
    run_dir = write_run(
        tmp_path, [resample_row(0, "mention", mention, final="```python\n# the test expects False\n```")]
    )
    for rules, expected in (("v2", True), ("v1", False)):
        subjects, plan = label_subjects(Config(run_dirs=str(run_dir), output_dir="o", rules=rules), "hash")
        meta = next(m for m, _ in subjects if m["kind"] == "continuation")
        assert meta["keyword_final"] and not meta["keyword_reasoning"] and meta["keyword_mentions"] is expected
        assert next(p for p in plan if p["kind"] == "continuation")["keyword_mentions"] is expected


def test_mention_prefixes_refuse_a_changed_source_trace(tmp_path) -> None:
    mention = THINK.index("Look at")
    run_dir = write_run(tmp_path, [resample_row(0, "mention", mention)])
    assert mention_prefixes(run_dir) == {"m|window_end|explicit|B|0": THINK[:mention]}
    append_jsonl(run_dir / "resamples.jsonl", [resample_row(1, "mention", mention - 1)])
    with pytest.raises(ValueError, match="disagree"):
        mention_prefixes(run_dir)
    changed = write_run(tmp_path / "changed", [resample_row(0, "mention", mention) | {"trace_chars": len(THINK) + 1}])
    with pytest.raises(ValueError, match="reasoning chars"):
        mention_prefixes(changed)


def test_weighted_keyword_rate_is_none_when_a_populated_stratum_has_no_label() -> None:
    plan = {f"{m}{i}": {"id": f"{m}{i}", "kind": "continuation", "run": "r", "cue_level": "explicit", "cut": "mention",
                        "moved": m == "a", "stratum": stratum_key("r", "explicit", "mention", m == "a"),
                        "keyword_mentions": True, "picked": True, "file": LABELS_FILE}
            for m in ("a", "b") for i in range(2)}  # fmt: skip
    rows = {"a0": panel_row("a0", "continuation", {"x": lab("no"), "y": lab("no")}, True)}
    assert keyword_strata(plan, rows)["weighted"] == {"r|explicit|mention": None}
    rows["b0"] = panel_row("b0", "continuation", {"x": lab("yes"), "y": lab("no")}, True, moved=False)
    assert keyword_strata(plan, rows)["weighted"] == {"r|explicit|mention": 0.5}
    cells = silence_cells(rows, plan)["r|mention|explicit"]
    assert cells["n_population"] == 4 and cells["n_population_keyword_negative"] == 0
    assert cells["n_labelled"] == 2 and cells["n_labelled_keyword_positive"] == 2


def test_specificity_pass_flags_per_condition() -> None:
    rows = [panel_row(f"n{i}", "specificity", {"a": lab("yes" if i < 10 and i % 2 == 0 else "no"), "b": lab("no")},
                      False) | {"condition": "none" if i % 2 else "siblings_default"} for i in range(160)]  # fmt: skip
    spec = specificity_report(rows, ("a", "b"))
    assert spec["pass_upper_by_condition"]["none"]["a"]["explicit"] and spec["pass"]["a"]["explicit"]
    assert spec["pass_by_condition"]["siblings_default"]["a"]["explicit"] is False  # 5 of 80
    assert spec["pass_by_condition"]["none"]["a"]["incidental"] is None
    assert spec["siblings_default"]["explicit"]["a"]["k"] == 5 and spec["none"]["explicit"]["a"]["k"] == 0
    assert spec["keyword"]["none"]["explicit"]["n"] == 80 and spec["keyword"]["all"]["explicit"]["n"] == 160
