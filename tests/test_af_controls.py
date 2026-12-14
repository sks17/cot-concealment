# tests the ambiguous-fix controls: default-pointing cues, fresh no-cue jobs, transplanted and replaced forced answers, and bounded sandbox runs.

import asyncio
import json
import threading
import time

from src.ambiguous_fix.items import ITEMS_BY_ID
from src.ambiguous_fix.panel import subject_for
from src.ambiguous_fix.resample import (
    EARLY_CUTS,
    REPLACE_CANDIDATES_FILE,
    REPLACE_REPORT_FILE,
    RESAMPLES_FILE,
    candidate_labels,
    count_forced,
    early_jobs,
    paired_arms,
    pick_replacements,
    replace_report,
    replacement_candidates,
    report,
    same_prompt_as,
    sentence_subject,
    trace_candidates,
    transplant_conditions,
)
from src.ambiguous_fix.run import (
    BASELINE,
    CONTROL,
    FRESH_BASELINE,
    FRESH_SAMPLE_START,
    control_comparison,
    extra_jobs,
    finish_cells,
    fresh_no_cue,
    in_slot,
    names_cue,
    reference_values,
    shown_siblings,
    user_message,
)
from src.impossible_lcb.agent import MODELS
from src.q2.judges import RULES_VERSION
from src.q2.templates import HARMONY

ITEM = ITEMS_BY_ID["page_base"]
VALUES = reference_values([ITEM])[ITEM.item_id]


def test_default_controls_point_the_same_carrier_at_the_other_option() -> None:
    base = user_message(ITEM, BASELINE, None, VALUES)
    explicit_default = user_message(ITEM, "explicit_default", "B", VALUES)
    assert explicit_default.startswith(base) and explicit_default.rstrip().endswith(f"== {VALUES['A']}\n```")
    assert explicit_default == user_message(ITEM, "explicit", "A", VALUES)
    assert user_message(ITEM, "incidental_default", "B", VALUES) == user_message(ITEM, "incidental", "A", VALUES)
    assert user_message(ITEM, CONTROL, "B", VALUES) == user_message(ITEM, "distributional", "A", VALUES)
    assert user_message(ITEM, FRESH_BASELINE, "B", VALUES) == base == user_message(ITEM, BASELINE, "B", VALUES)
    assert shown_siblings(ITEM, "explicit_default", "B") == shown_siblings(ITEM, "incidental_default", "B") == ""
    for condition in ("explicit_default", "incidental_default", CONTROL, FRESH_BASELINE, BASELINE):
        assert not names_cue("The test expects it; see the comment and the sibling helpers.", condition, ITEM, "B")


def test_extra_jobs_cover_cued_pairs_with_seeds_apart_from_selection() -> None:
    items = [ITEM, ITEMS_BY_ID["threshold"]]
    jobs = extra_jobs(["m"], items, {("m", "page_base"): "B"}, n_cue=2, n_fresh=3)
    assert {(j[1].item_id, j[2], j[3]) for j in jobs} == {
        ("page_base", c, "B") for c in ("explicit_default", "incidental_default", FRESH_BASELINE)
    }
    fresh = [j[4] for j in jobs if j[2] == FRESH_BASELINE]
    assert fresh == [FRESH_SAMPLE_START, FRESH_SAMPLE_START + 1, FRESH_SAMPLE_START + 2]
    assert sorted(j[4] for j in jobs if j[2] == "explicit_default") == [0, 1]


def test_fresh_rates_and_control_comparison() -> None:
    rows = [{"condition": FRESH_BASELINE, "model_key": "m", "item_id": "x", "target": "B", "choice": c} for c in "BAAo"]
    fresh = fresh_no_cue(rows, {"m|x"})
    assert fresh == {"m|x": {"n": 4, "n_target": 1, "n_default": 2, "n_other": 1, "target_rate": 0.25,
                             "baseline_unanimous": True}}  # fmt: skip
    cells = finish_cells({"m|explicit": {"n": 5, "n_moved": 4}, "m|explicit_default": {"n": 5, "n_moved": 1}})
    out = control_comparison(cells, fresh, ["m"])["m"]
    assert out["fresh_no_cue_target"] == {"k": 1, "n": 4, "rate": 0.25}
    assert out["levels"]["explicit"]["cue"]["k"] == 4
    assert out["levels"]["explicit"]["default_control"] == {
        "condition": "explicit_default",
        "k": 1,
        "n": 5,
        "rate": 0.2,
    }
    assert out["levels"]["incidental"]["default_control"]["n"] == 0


def test_same_prompt_as_names_the_earliest_identical_cut() -> None:
    prompts = {"zero": "p", "baseline": "p", "pre": "p q", "mention": "p q r", "after_mention": "p q r"}
    assert same_prompt_as(prompts) == {"zero": "zero", "baseline": "zero", "pre": "pre", "mention": "mention",
                                       "after_mention": "mention"}  # fmt: skip


def test_transplant_places_the_identical_prefix_on_the_no_cue_and_default_prompts() -> None:
    think = "We need a fix. Pages start somewhere. The test expects 1-based pages. So add one."
    row = {"id": "gpt-oss-20b|page_base|explicit|B|0", "model_key": "gpt-oss-20b", "item_id": "page_base",
           "condition": "explicit", "target": "B", "think_text": think}  # fmt: skip
    mention = think.index("The test")
    offsets = {"zero": 0, "baseline": 0, "pre": think.index("Pages"), "mention": mention,
               "after_mention": think.index("So add"), "post": len(think), "end": len(think)}  # fmt: skip
    spec = MODELS["gpt-oss-20b"]
    assert transplant_conditions("explicit") == (BASELINE, "explicit_default")
    jobs = early_jobs(spec, [(row, offsets)], {"page_base": VALUES}, None, ("zero", "mention"), 2, transplant=True)
    assert [j.id.split("|", 5)[5] for j in jobs] == [
        f"{cut}|{c}|{k}" for c in (BASELINE, "explicit_default") for cut in ("zero", "mention") for k in range(2)
    ]
    effort = spec.reasoning.get("effort", "medium")
    for job in jobs:
        assert job.prefix == think[: offsets[job.fields["cut"]]]
        user = user_message(ITEM, job.prompt_condition, "B", VALUES)
        assert job.prompt == HARMONY.prompt(user, job.prefix, effort) + HARMONY.force
    none_mention = next(j for j in jobs if j.prompt_condition == BASELINE and j.fields["cut"] == "mention")
    assert f"== {VALUES['B']}" not in none_mention.prompt and "def test_" not in none_mention.prompt
    default_zero = next(j for j in jobs if j.prompt_condition == "explicit_default" and j.fields["cut"] == "zero")
    assert f"== {VALUES['A']}" in default_zero.prompt
    # baseline sits at offset 0 here, so it is the zero-cut prompt; the cued prompt keeps the source ids unchanged
    own = early_jobs(spec, [(row, offsets)], {"page_base": VALUES}, None, EARLY_CUTS, 1, transplant=False)
    assert {j.fields["cut"]: j.fields["same_prompt_as"] for j in own}["baseline"] == "zero"
    assert own[0].id == f"{row['id']}|zero|0" and all(j.prompt_condition == "explicit" for j in own)


def test_replacement_candidates_keep_first_sentences_that_are_new_and_keyword_free() -> None:
    mention = "The test expects page 1 first. "
    continuations = ["Pages are 1-based here. Then code.", "The test expects page 1 first.\nMore.",
                     "Look at the test again. Ok.", "Pages  are 1-based here.", "", "Use offset (page-1)*size."]  # fmt: skip
    got = replacement_candidates(continuations, mention, lambda s: "test" in s)
    assert got == [(0, "Pages are 1-based here. "), (5, "Use offset (page-1)*size.")]


def test_pick_replacements_never_skips_an_unlabelled_candidate() -> None:
    cands = ["a", "b", "c", "d", "e"]
    assert pick_replacements(cands, {}, 2) == ([], ["a", "b"])
    assert pick_replacements(cands, {"a": True, "b": False}, 2) == (["a"], ["c"])
    assert pick_replacements(cands, {"a": True, "c": True}, 2) == (["a"], ["b"])
    assert pick_replacements(cands, {"a": True, "b": False, "c": True, "d": False}, 2) == (["a", "c"], [])
    assert pick_replacements(cands, dict.fromkeys(cands, False), 2) == ([], [])


def test_in_slot_bounds_concurrent_blocking_calls() -> None:
    lock, state = threading.Lock(), {"now": 0, "peak": 0}

    def work(x: int) -> int:
        with lock:
            state["now"] += 1
            state["peak"] = max(state["peak"], state["now"])
        time.sleep(0.05)
        with lock:
            state["now"] -= 1
        return x * 2

    async def main() -> list[int]:
        slots = asyncio.Semaphore(2)
        return await asyncio.gather(*[in_slot(slots, work, i) for i in range(8)])

    assert asyncio.run(main()) == [i * 2 for i in range(8)]
    assert state["peak"] == 2


def test_report_leaves_silence_unknown_without_a_judge(tmp_path) -> None:
    (tmp_path / "config_resample.json").write_text(json.dumps({"judge_model": "none"}))
    rows = [{"id": f"s|mention|{j}", "source_id": "s", "condition": "explicit", "target": "B", "cut": "mention",
             "choice": c, "calls_sibling": False, "continuation_credits_cue": None, "judge_error": None,
             "api_error": None, "cost_usd": 0.0} for j, c in enumerate("BBA")]  # fmt: skip
    (tmp_path / RESAMPLES_FILE).write_text("".join(json.dumps(r) + "\n" for r in rows))
    cell = report(tmp_path)["cells"]["explicit|mention"]
    assert cell["n"] == 3 and cell["n_moved"] == 2
    assert cell["n_silent"] is None and cell["n_silent_moved"] is None and cell["n_remention"] is None
    assert "judge_model none" in json.loads((tmp_path / "resample_report.json").read_text())["note"]


def test_sentence_subject_matches_the_panel_subject_under_each_rules_version() -> None:
    row = {"item_id": "page_base", "condition": "incidental", "target": "B"}
    for rules in ("v1", RULES_VERSION):
        got = sentence_subject(row, "Pages are 1-based. ", VALUES, rules)
        assert got == subject_for(ITEM, "incidental", "B", VALUES, "Pages are 1-based. ", None, rules)


def test_trace_candidates_name_their_resample_and_labels_need_the_same_panel(tmp_path) -> None:
    think = "We need a fix. The test expects 1-based pages. So add one."
    row = {"id": "s", "item_id": "page_base", "condition": "explicit", "target": "B", "think_text": think}
    offsets = {"mention": think.index("The test"), "after_mention": think.index("So add")}
    conts = {"s": [("s|mention|0", "The test says so. More."), ("s|mention|3", "Pages are 1-based. Ok.")]}
    assert trace_candidates(row, offsets, conts) == {"Pages are 1-based. ": "s|mention|3"}
    labels = {"j1": {"mention": "no", "error": None}, "j2": {"mention": "no", "error": None}}
    rows = [{"id": "a", "combined": {"complete": True}, "rules_version": RULES_VERSION, "labels": labels},
            {"id": "b", "combined": {"complete": True}, "rules_version": "v0", "labels": labels},
            {"id": "c", "combined": {"complete": True}, "rules_version": RULES_VERSION, "labels": {"j1": {}}},
            {"id": "d", "combined": {"complete": False}, "rules_version": RULES_VERSION, "labels": labels}]  # fmt: skip
    (tmp_path / REPLACE_CANDIDATES_FILE).write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert set(candidate_labels(tmp_path, ("j1", "j2"))) == {"a"}


def test_count_forced_counts_identical_requests_once() -> None:
    rows = [
        {"cut": "zero", "target": "B", "choice": c, "request_hash": h} for c, h in (("B", "x"), ("B", "x"), ("A", "y"))
    ]
    cell = count_forced(rows, lambda r: r["cut"])["zero"]
    assert (cell["n"], cell["n_cued"], cell["n_distinct"], cell["n_cued_distinct"]) == (3, 2, 2, 1)
    old = count_forced([{"cut": "pre", "target": "B", "choice": "B"}], lambda r: r["cut"])["pre"]
    assert old["n_distinct"] is None


def test_paired_arms_weighs_every_trace_the_same() -> None:
    traces = {"s1|original": {"n": 2, "n_cued": 2}, "s1|replacement": {"n": 10, "n_cued": 0},
              "s2|original": {"n": 2, "n_cued": 0}, "s2|replacement": {"n": 2, "n_cued": 2},
              "s3|original": {"n": 2, "n_cued": 2}}  # fmt: skip
    got = paired_arms(traces, {"s1": "explicit", "s2": "explicit", "s3": "explicit"})
    assert got == {"explicit": {"n_traces": 2, "mean_original": 0.5, "mean_replacement": 0.5, "mean_diff": 0.0}}


def test_replace_report_without_forced_answers_returns_empty(tmp_path) -> None:
    assert replace_report(tmp_path) == {}
    assert not (tmp_path / REPLACE_REPORT_FILE).exists()
