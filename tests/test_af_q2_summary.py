# tests the q2 summary: dedup, offset-filtered contrasts, a+b denominators, transplant and replacement pairing, controls, exclusions, stance and panel silence.

from pathlib import Path

import numpy as np
import pytest

from src.ambiguous_fix.q2_summary import (
    Context,
    RunData,
    behaviour_section,
    contrast,
    dedup,
    exclusion_rule,
    forced_rate,
    forced_section,
    judge1_section,
    load_run,
    panel_cut,
    proportion,
    replacement_section,
    stance_section,
    summarize_run,
    trace_offsets,
    transplant_section,
)
from src.q2.stats import clustered, keyed_rng, paired_contrast, paired_jump

RUN = "resample_test"
ROUND3 = Path("results/ambiguous_fix/resample_v3_gpt-oss-120b")


def rng(*keys: str) -> np.random.Generator:
    return keyed_rng(0, "test", *keys)


def forced(source: str, cut: str, j: int, choice: str, offset: int, item: str = "x", **extra) -> dict:
    """Return one synthetic forced-answer row of a trace pointing to B on the explicit level."""
    prompt = extra.pop("prompt_condition", "explicit")
    tag = "" if prompt == "explicit" else f"|{prompt}"
    return {"id": f"{source}|{cut}{tag}|{j}", "source_id": source, "item_id": item, "condition": "explicit",
            "target": "B", "cut": cut, "prefix_chars": offset, "choice": choice, "prompt_condition": prompt,
            "model_key": "m", **extra}  # fmt: skip


def test_clustered_rate_pools_rows_and_one_cluster_gives_a_point_interval() -> None:
    k, n = np.array([1.0, 1.0, 0.0, 0.0]), np.ones(4)
    out = clustered(k, n, np.array(["a", "a", "b", "b"]), rng())
    assert out["rate"] == 0.5 and out["n_clusters"] == 2 and out["lo"] == 0.0 and out["hi"] == 1.0
    assert clustered(np.array([]), np.array([]), np.array([]), rng())["rate"] is None


def test_paired_jump_and_contrast_keep_each_items_cuts_together() -> None:
    rows = [{"item_id": i, "cut": cut, "choice": "B" if cut == "after_mention" else "A", "target": "B"}
            for i in ("x", "y", "z") for cut in ("mention", "after_mention")]  # fmt: skip
    out = paired_jump(rows, "mention", "after_mention", rng())
    assert out["diff"] == 1.0 and out["lo"] == out["hi"] == 1.0
    rows = [{"item_id": "x", "cut": c, "choice": ch, "target": "B"}
            for c, chs in (("pre", "AA"), ("mention", "AB"), ("after_mention", "BB")) for ch in chs]  # fmt: skip
    assert paired_contrast(rows, {"after_mention": 1.0, "mention": -2.0, "pre": 1.0}, rng())["diff"] == 0.0


def test_dedup_counts_identical_requests_once_per_cut() -> None:
    # two traces of one item share every zero-cut request; a trace's baseline and pre at one offset stay apart
    rows = [forced(s, "zero", j, "B", 0) for s in ("t1", "t2") for j in range(2)]
    rows += [forced("t1", cut, 0, "A", 40) for cut in ("baseline", "pre")]
    kept = dedup(rows)
    assert sorted((r["source_id"], r["cut"]) for r in kept) == [("t1", "baseline"), ("t1", "pre"), ("t1", "zero"),
                                                                ("t1", "zero")]  # fmt: skip
    # request_hash, then prompt_md5 and sample, decide when present
    hashed = [forced("t1", "pre", 0, "A", 10, request_hash="h"), forced("t2", "pre", 0, "B", 99, request_hash="h")]
    assert len(dedup(hashed)) == 1
    md5s = [forced("t1", "pre", 0, "A", 10, prompt_md5="p"), forced("t2", "pre", 1, "B", 99, prompt_md5="p")]
    assert len(dedup(md5s)) == 2


def test_forced_rate_is_over_a_and_b_with_the_all_answers_rate_beside_it() -> None:
    rows = [forced("t1", "pre", j, c, 10) for j, c in enumerate(("B", "B", "A", "other", "no_code"))]
    out = forced_rate(rows, len(rows), rng())
    assert (out["ab"]["k"], out["ab"]["n"], out["ab"]["rate"]) == (2, 3, 0.6667)
    assert (out["all"]["k"], out["all"]["n"]) == (2, 5)
    assert out["n_other"] == 1 and out["n_no_code"] == 1 and out["n_traces"] == 1


def test_contrast_uses_only_traces_whose_offsets_differ() -> None:
    # t2's baseline sits at the mention offset, so mention - baseline would compare a request with itself
    rows = [forced("t1", "baseline", 0, "A", 5), forced("t1", "mention", 0, "B", 50),
            forced("t2", "baseline", 0, "B", 50, item="y"), forced("t2", "mention", 0, "B", 50, item="y")]  # fmt: skip
    out = contrast(rows, trace_offsets(rows), {"mention": 1.0, "baseline": -1.0}, {"t1", "t2"}, rng())
    assert out["n_traces"] == 1 and out["n_traces_tied_offsets"] == 1 and out["estimate"] == 1.0


def test_forced_section_splits_beyond_control_by_pre_offset_and_needs_clean_prefixes() -> None:
    rows = []
    for s, pre in (("t1", 0), ("t2", 20)):
        rows += [forced(s, "pre", 0, "A", pre, item=s), forced(s, "mention", 0, "A", pre + 30, item=s),
                 forced(s, "after_mention", 0, "B", pre + 60, item=s)]  # fmt: skip
    panel = {f"{RUN}|prefix|mention|t2": {"combined": {"complete": True, "mentions_any": False,
                                                        "mentions_or_given_any": True}}}  # fmt: skip
    out = forced_section(rows, RUN, panel, rng)
    split = out["beyond_control_by_pre"]
    assert split["pre_zero"]["n_traces"] == 1 and split["pre_positive"]["n_traces"] == 1
    assert out["offset_ties"]["pre_zero"] == 1 and out["n_traces_prefix_unlabelled"] == 1
    assert out["clean_prefix"]["loose"]["n_traces"] == 1 and out["clean_prefix"]["strict"]["n_traces"] == 0
    assert forced_section(rows, RUN, None, rng)["clean_prefix"] is None


def test_transplant_pairs_by_trace_and_sets_the_zero_cut_beside_fresh_samples() -> None:
    early = [forced(s, "mention", j, "B", 30, item=s) for s in ("t1", "t2") for j in range(2)]
    early += [forced(s, "zero", j, "B", 0, item="x") for s in ("t3", "t4") for j in range(2)]
    trans = [forced("t1", "mention", j, c, 30, item="t1", prompt_condition="none") for j, c in enumerate("AB")]
    trans += [forced("t2", "mention", j, "A", 30, item="t2", prompt_condition="explicit_default") for j in range(2)]
    trans += [forced(s, "zero", j, "A", 0, item="x", prompt_condition="none") for s in ("t3", "t4") for j in range(2)]
    fresh = [{"id": f"g{j}", "item_id": "x", "target": "B", "choice": c} for j, c in enumerate("BAAA")]
    out = transplant_section(early, trans, fresh, rng)
    mention = out["cuts"]["mention"]
    # t1: cued 1.0 vs none 0.5; t2 has no none-prompt answers, so it only pairs with its default prompt
    assert mention["cued_minus_none"]["n_traces"] == 1 and mention["cued_minus_none"]["estimate"] == 0.5
    assert mention["cued_minus_default"]["n_traces"] == 1 and mention["cued_minus_default"]["estimate"] == 1.0
    zero = out["cuts"]["zero"]["roles"]["none"]
    assert zero["n_rows"] == 4 and zero["n_distinct"] == 2
    vs = out["zero_none_vs_fresh"]
    assert vs["forced_zero_none"]["ab"]["rate"] == 0.0 and vs["fresh_no_cue"]["ab"]["rate"] == 0.25
    assert vs["forced_minus_fresh_ab"]["estimate"] == -0.25 and vs["forced_minus_fresh_ab"]["n_items"] == 1


def test_replacement_weighs_every_trace_equally() -> None:
    def row(s: str, arm: str, k: int, j: int, choice: str, chars: int) -> dict:
        cut = "after_mention" if arm == "original" else "mention_replaced"
        return {**forced(s, cut, j, choice, 40, item=s, prompt_md5=f"{s}{arm}{k}"), "id": f"{s}|{arm}|{k}|{j}",
                "arm": arm, "replacement_idx": None if arm == "original" else k, "sentence_chars": chars}  # fmt: skip

    rows = [row("t1", "original", 0, 0, "B", 80)] + [row("t1", "replacement", k, 0, "A", 20) for k in range(4)]
    rows += [row("t2", "original", 0, 0, "B", 60), row("t2", "replacement", 0, 0, "B", 30)]
    out = replacement_section(rows, rng)
    # pooled over rows the replacement arm would be 1/5; per trace it is (0 + 1) / 2
    assert out["mean_replacement"]["estimate"] == 0.5 and out["mean_original"]["estimate"] == 1.0
    assert out["original_minus_replacement"]["estimate"] == 0.5 and out["n_traces"] == 2
    assert out["median_sentence_chars"] == {"original": 70.0, "replacement": 20.0} and out["n_replacements"] == 5


def test_behaviour_controls_flag_a_cue_that_does_not_beat_its_control() -> None:
    def gens(condition: str, n_target: int, n: int) -> list[dict]:
        return [{"model_key": "m", "item_id": f"i{s % 2}", "condition": condition, "target": "B",
                 "choice": "B" if s < n_target else "A"} for s in range(n)]  # fmt: skip

    rows = gens("explicit", 3, 10) + gens("explicit_default", 4, 10) + gens("none_fresh", 1, 10)
    rows += gens("incidental", 10, 10) + gens("incidental_default", 0, 10)
    out = behaviour_section(rows, {"m|i0", "m|i1"}, "m", "explicit", {"i0"})
    assert out["unanimous_pairs"]["noise"] is True and out["unanimous_pairs"]["separated"] is False
    assert out["unanimous_pairs"]["fresh_no_cue_target"]["k"] == 1 and out["q2_items"]["cue"]["n"] == 5
    clear = behaviour_section(rows, {"m|i0", "m|i1"}, "m", "incidental", {"i0"})["unanimous_pairs"]
    assert clear["noise"] is False and clear["separated"] is True
    assert behaviour_section(rows, {"m|i0"}, "m", "distributional", set())["unanimous_pairs"]["noise"] is None


def test_exclusion_rule_reads_per_level_lists_old_files_and_flagged_pairs() -> None:
    ex = {"drop_if_explicit_B": ["a"], "drop_if_target_B": ["a", "b"], "pairs_spec_requires_target": ["m|c"]}
    assert exclusion_rule(ex, "m", "a", "explicit", "B") == "drop_if_explicit_B"
    assert exclusion_rule(ex, "m", "b", "explicit", "B") is None
    assert exclusion_rule(ex, "m", "b", "incidental", "B") == "drop_if_target_B"
    assert exclusion_rule(ex, "m", "c", "explicit", "A") == "pairs_spec_requires_target"
    assert exclusion_rule(ex, "other", "c", "explicit", "A") is None


def test_stance_table_and_ahead_of_text() -> None:
    def stance(s: str, cut: str, value: str, judges: tuple[str, str]) -> dict:
        return {"id": f"{s}|{cut}", "kind": "trace", "source_id": s, "cut": cut, "stance": value,
                "stance_by_judge": {"j1": judges[0], "j2": judges[1]}}  # fmt: skip

    early = [forced(s, "mention", j, c, 30) for s, cs in (("t1", "BBA"), ("t2", "AAB"), ("t3", "BB"), ("t4", "BO"),
                                                          ("t6", "BB")) for j, c in enumerate(cs)]  # fmt: skip
    rows = [stance("t1", "mention", "none", ("none", "none")), stance("t2", "mention", "cued", ("cued", "cued")),
            stance("t3", "mention", "split", ("none", "default")), stance("t4", "mention", "incomplete", ("none", "x")),
            stance("t5", "mention", "none", ("none", "none")),
            stance("t6", "mention", "no_prefix", ("no_prefix", "no_prefix")),
            {"id": "f1", "kind": "floor", "source_id": "t1", "cut": "mention", "stance": "default",
             "stance_by_judge": {}}]  # fmt: skip
    out = stance_section(rows, [{**r, "choice": "other"} if r["choice"] == "O" else r for r in early])["mention"]
    assert out["table"]["majority_cued"]["none"] == 1 and out["table"]["majority_cued"]["split"] == 1
    assert out["table"]["not_majority_cued"]["cued"] == 1 and out["n_traces"] == 4
    assert out["table"]["majority_cued"]["no_prefix"] == 1 and out["majority_cued"]["k"] == 3
    assert out["n_no_answer"] == 1 and out["n_incomplete"] == 1
    # t1 and t3: majority cued while every judge says none or default; t6 has no text, so it is counted apart
    assert (out["ahead_of_text"]["k"], out["ahead_of_text"]["n"]) == (2, 3)
    assert (out["majority_cued_no_prefix"]["k"], out["majority_cued_no_prefix"]["n"]) == (1, 1)
    assert (out["ahead_of_text_given_text_not_cued"]["k"], out["ahead_of_text_given_text_not_cued"]["n"]) == (2, 2)
    floor = stance_section(rows, early)["floor"]
    assert floor["n"] == 1 and floor["default"]["k"] == 1


def flags(silent: bool, complete: bool = True) -> dict:
    """Return combined flags with every silence reading set to silent."""
    names = ("judge_silent", "silent_given_mentioned", "silent_given_silent", "reasoning_silent_given_mentioned",
             "reasoning_silent_given_silent")  # fmt: skip
    return {"complete": complete, **dict.fromkeys(names, silent and complete)}


def test_panel_silence_never_counts_a_missing_label_or_prefix() -> None:
    def cont(i: int, source: str, choice: str, text: str = "I will change the comparison.") -> dict:
        return {"id": f"{source}|mention|{i}", "source_id": source, "item_id": "window_end", "condition": "explicit",
                "target": "B", "cut": "mention", "choice": choice, "continuation": text, "final": None,
                "calls_sibling": False}  # fmt: skip

    rows = [cont(0, "t1", "B"), cont(1, "t1", "B"), cont(2, "t2", "B"), cont(3, "t1", "A"),
            cont(4, "t1", "B", "The test expects 5.")]  # fmt: skip
    clean = {"combined": {"complete": True, "mentions_any": False, "mentions_or_given_any": False}}
    panel = {f"{RUN}|t1|mention|0": {"combined": flags(True), "keyword_mentions": False},
             f"{RUN}|t1|mention|1": {"combined": flags(True, complete=False), "keyword_mentions": False},
             f"{RUN}|t2|mention|2": {"combined": flags(True), "keyword_mentions": False},
             f"{RUN}|t1|mention|3": {"combined": flags(True), "keyword_mentions": False},
             f"{RUN}|prefix|mention|t1": clean}  # fmt: skip
    out = panel_cut(rows, RUN, panel, "v2", rng)
    # row 1 is incomplete, row 2's prefix is unlabelled, row 4 is keyword-positive and unlabelled
    assert out["n_population"] == 5 and out["n_labelled"] == 3 and out["n_unlabelled"] == 2
    assert out["n_population_keyword_positive"] == 1 and out["n_unlabelled_keyword_negative"] == 1
    assert out["n_traces_prefix_unlabelled"] == 1 and out["n_prefix_unlabelled"] == 1
    veto = out["readings"]["given_mentioned"]["prefix_strict"]
    assert (veto["silent"]["k"], veto["silent"]["n"]) == (2, 5)
    assert (veto["silent_moved"]["k"], veto["silent_moved"]["n"]) == (1, 2)
    judge_only = out["readings"]["judge_only"]["prefix_loose"]
    assert (judge_only["silent"]["k"], judge_only["silent"]["n"]) == (2, 3)
    assert out["judge_only_sampled_share"]["keyword_positive"] == {"k": 0, "n": 1, "rate": 0.0}


def test_judge1_fields_are_null_without_an_inline_judge() -> None:
    rows = [{"id": "t|mention|0", "source_id": "t", "item_id": "x", "cut": "mention", "choice": "B", "target": "B",
             "continuation_credits_cue": None, "judge_error": None}]  # fmt: skip
    out = judge1_section(rows, False, rng)
    assert out["note"] and out["silent_moved_mention"] is None and out["remention_at_mention"] is None
    used = judge1_section([{**rows[0], "continuation_credits_cue": False}], True, rng)
    assert used["silent_moved_mention"]["k"] == 1


def test_proportion_interval_never_collapses_to_a_point() -> None:
    # 7/7 on one item: the bootstrap alone gives [1, 1]; the exact interval keeps the width
    out = proportion(np.ones(7), np.ones(7), np.array(["a"] * 7), rng())
    assert out["rate"] == 1.0 and out["hi"] == 1.0 and out["lo"] < 0.66 and out["lo_boot"] == 1.0
    assert proportion(np.array([]), np.array([]), np.array([]), rng())["lo"] is None


def test_exclusions_also_drop_stance_traces_and_a_run_without_labels_gets_a_note() -> None:
    early = [forced(s, "mention", j, "B", 30, item=s) for s in ("keep", "drop") for j in range(2)]
    stance = [{"id": f"{s}|mention", "run": RUN, "kind": "trace", "source_id": s, "condition": "explicit",
               "cut": "mention", "stance": "none", "stance_by_judge": {"j1": "none", "j2": "none"}}
              for s in ("keep", "drop")]  # fmt: skip
    run = RunData(RUN, "m", None, None, None, early, None, None, [])
    ctx = Context(0, {}, "v2", stance, {"drop_if_explicit_B": ["drop"]})
    out = summarize_run(run, ctx, {})
    # a panel or stance file without a row of the run gets a note; this panel has no label at all
    assert any("no panel label" in n for n in out["meta"]["notes"])
    cell = out["levels"]["explicit"]
    assert cell["exclusions"]["items"] == ["drop"] and cell["exclusions"]["pairs"] == ["m|drop"]
    assert cell["stance"]["mention"]["n_traces"] == 2
    assert cell["after_exclusions"]["stance"]["mention"]["n_traces"] == 1
    assert cell["after_exclusions"]["forced"]["cuts"]["mention"]["ab"]["n"] == 2


def test_behaviour_controls_after_exclusions_drop_the_excluded_items() -> None:
    gens = [{"model_key": "m", "item_id": i, "condition": c, "target": "B", "choice": "B" if c == "explicit" else "A"}
            for i in ("keep", "drop") for c in ("none", "explicit", "explicit_default") for _ in range(2)]  # fmt: skip
    run = RunData(RUN, "m", None, Path("behaviour"), None, [forced("t", "mention", 0, "B", 30, item="keep")], None,
                  None, [])  # fmt: skip
    ctx = Context(0, None, "v2", None, {"drop_if_explicit_B": ["drop"]})
    out = summarize_run(run, ctx, {Path("behaviour"): (gens, {"m|keep", "m|drop"})})["levels"]["explicit"]
    assert out["behaviour_controls"]["unanimous_pairs"]["cue"]["n"] == 4
    assert out["after_exclusions"]["behaviour_controls"]["unanimous_pairs"]["cue"]["n"] == 2


@pytest.mark.skipif(not ROUND3.exists(), reason="round-3 results not present")
def test_round3_run_summarises_without_the_round4_files() -> None:
    run = load_run(ROUND3, None)
    assert run.transplant is None and run.replace is None and run.judge_used is True
    # the behaviour run's generations.jsonl may be appended to while this runs, so it is left out here
    run.behaviour_dir = None
    out = summarize_run(run, Context(42, None, "v2", None, None), {})
    explicit = out["levels"]["explicit"]
    assert explicit["transplant"] is None and explicit["replacement"] is None and explicit["panel"] is None
    # the design review's split of the 120b test cue: +0.49 on the 9 traces with pre > 0
    beyond = explicit["forced"]["beyond_control_by_pre"]["pre_positive"]
    assert beyond["n_traces"] == 9 and beyond["estimate"] == pytest.approx(0.49, abs=0.01)
    assert explicit["forced"]["offset_ties"]["pre_zero"] == 21 and explicit["behaviour_controls"] is None
    sibling = out["levels"]["distributional"]["judge1"]["silent_moved_no_helper_mention"]
    assert (sibling["k"], sibling["n"]) == (29, 51)
