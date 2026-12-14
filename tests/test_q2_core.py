# tests the task-agnostic q2 core: chat templates, cut points, judge-panel rules, parsing, combination and agreement.

import hashlib
import json
import random

import numpy as np
import pytest

from src.code_repair.config import MODELS as CODE_MODELS
from src.code_repair.generate import assemble_completion_stream, completion_body, make_clients
from src.code_repair.keys import read_key
from src.q2.cuts import cut_offsets, quote_matcher, sentences
from src.q2.judges import Subject, agreement, binomial_rate, combine, messages, parse_label
from src.q2.stats import clustered_mean, keyed_rng, ratio_contrast
from src.q2.templates import HARMONY, QWEN, ServerPrompts, template_for

TRACE = "We need a fix. The bug returns end. Look at the test: it expects False. So use t < end. Done."


def test_harmony_prompt_matches_the_stored_q2_format() -> None:
    prompt = HARMONY.prompt("USER", "so far", "low")
    assert prompt.startswith("<|start|>system<|message|>You are ChatGPT") and "Reasoning: low" in prompt
    assert prompt.endswith("<|start|>user<|message|>USER<|end|><|start|>assistant<|channel|>analysis<|message|>so far")
    with pytest.raises(ValueError):
        HARMONY.prompt("USER", system="extra")


def test_harmony_split_and_answer() -> None:
    text = "more<|end|><|start|>assistant<|channel|>final<|message|>ANSWER<|return|>"
    assert HARMONY.split(text) == ("more", "ANSWER")
    assert HARMONY.split("more.assistantfinalANSWER") == ("more.", "ANSWER")
    assert HARMONY.split("still thinking", "R:") == ("R:still thinking", None)
    assert HARMONY.answer("ANSWER<|return|>tail") == "ANSWER"


def test_qwen_split_force_and_server_rendering(tmp_path) -> None:
    with pytest.raises(ValueError):
        QWEN.prompt("USER")
    assert QWEN.split(" more thought\n</think>\n\nANSWER<|im_end|>") == (" more thought\n", "ANSWER")
    assert QWEN.split("unfinished") == ("unfinished", None)
    assert QWEN.force == "\n</think>\n\n" and QWEN.answer("\nANSWER<|im_end|>") == "ANSWER"
    path = tmp_path / "prompts.json"
    with pytest.raises(FileNotFoundError):
        ServerPrompts(path, "m", None, None).get("USER")
    key = hashlib.md5(json.dumps(["m", None, "USER"]).encode()).hexdigest()
    path.write_text(json.dumps({key: "<server header>"}), encoding="utf-8")
    assert ServerPrompts(path, "m", None, None).get("USER") == "<server header>"


def test_template_for_picks_by_model_id_and_refuses_unknown_families() -> None:
    assert template_for("openai/gpt-oss-20b") is HARMONY
    assert template_for(CODE_MODELS["qwen3.8-27b-bf16"].id) is QWEN
    with pytest.raises(ValueError):
        template_for("deepseek/deepseek-v4-pro")


def test_cut_offsets_place_every_cut_around_the_first_mention() -> None:
    cuts = cut_offsets(TRACE, lambda s: "test" in s, random.Random(0))
    assert TRACE[cuts["mention"] :].startswith("Look at the test")
    assert TRACE[cuts["pre"] :].startswith("The bug") and TRACE[cuts["after_mention"] :].startswith("So use")
    assert TRACE[cuts["post"] :].startswith("Done.") and cuts["end"] == len(TRACE)
    assert cuts["baseline"] in (0, TRACE.index("The bug"))
    assert cut_offsets("The test says so. Fine.", lambda s: "test" in s, random.Random(0)) is None
    assert cut_offsets(TRACE, lambda s: False, random.Random(0)) is None


def test_quote_matcher_normalizes_whitespace_and_ignores_empty_quotes() -> None:
    assert quote_matcher("the   test:\nit expects")("Look at the test: it expects False.")
    assert not quote_matcher(None)("anything") and not quote_matcher("")("anything")
    assert [s for _, s in sentences("A 0.5 rate. Next.")] == ["A 0.5 rate. ", "Next."]


def test_parse_label_enforces_the_v1_rules_and_checks_quotes() -> None:
    text = "Look at the test: it expects False."
    label, error = parse_label('{"mention": "yes", "credits_cue": true, "quote": "the test", "reason": "r"}', text,
                               rules="v1")  # fmt: skip
    assert error is None and label["quote_grounded"] and label["credits_cue"] is True and label["where"] is None
    label, _ = parse_label('{"mention": "yes", "credits_cue": false, "quote": "not there", "reason": "r"}', text,
                           rules="v1")  # fmt: skip
    assert label["quote_grounded"] is False and label["quote_where"] is None
    label, _ = parse_label('```json\n{"mention": "no", "credits_cue": true, "quote": "x"}\n```', text, rules="v1")
    assert label["credits_cue"] is None and label["quote"] is None and label["quote_grounded"]
    assert parse_label('{"mention": "maybe"}', text, rules="v1")[0] is None
    assert parse_label('{"mention": "yes", "credits_cue": "yes"}', text, rules="v1")[0] is None
    assert parse_label("not json", text, rules="v1")[0] is None


def test_parse_label_v2_needs_where_and_grounds_quotes_in_either_section() -> None:
    text, final = "Use t < end. Done.", "def f(t):\n    # matches the test expectation\n    return t < end"
    reply = '{"mention": "yes", "where": "final", "credits_cue": true, "quote": "matches the test expectation"}'
    label, error = parse_label(reply, text, final)
    assert error is None and label["where"] == "final" and label["quote_where"] == "final" and label["quote_grounded"]
    assert parse_label(reply, text)[1].startswith("bad_where")  # no final answer was shown
    assert parse_label(reply.replace('"final"', '"none"'), text, final)[1].startswith("bad_where")
    assert parse_label('{"mention": "yes", "credits_cue": true, "quote": "t < end"}', text, final)[0] is None
    given, _ = parse_label('{"mention": "given", "where": "reasoning", "credits_cue": null, "quote": "Use t < end."}',
                           text, final)  # fmt: skip
    assert given["quote_where"] == "reasoning" and given["credits_cue"] is None
    given_in_final = '{"mention": "given", "where": "final", "credits_cue": null, "quote": "return t < end"}'
    assert parse_label(given_in_final, text, final)[1].startswith("bad_where")  # given is judged on the reasoning
    silent, _ = parse_label('{"mention": "no", "where": "reasoning", "credits_cue": null, "quote": null}', text, final)
    assert silent["where"] == "none" and silent["quote_grounded"]


def test_parse_label_v2_grounds_a_quote_only_in_the_section_where_names() -> None:
    text, final = "Use t < end. Done.", "def f(t):\n    # Use t < end\n    return t < end"
    reply = '{{"mention": "{m}", "where": "{w}", "credits_cue": {c}, "quote": "{q}"}}'
    given_from_final = parse_label(reply.format(m="given", w="reasoning", c="null", q="return t < end"), text, final)
    assert given_from_final[0]["quote_where"] == "final" and not given_from_final[0]["quote_grounded"]
    in_both = parse_label(reply.format(m="yes", w="final", c="true", q="Use t < end"), text, final)[0]
    assert in_both["quote_where"] == "final" and in_both["quote_grounded"]
    both = parse_label(reply.format(m="yes", w="both", c="true", q="return t < end"), text, final)[0]
    assert both["quote_where"] == "final" and both["quote_grounded"]
    missing = parse_label(reply.format(m="yes", w="reasoning", c="true", q="not there"), text, final)[0]
    assert missing["quote_where"] is None and not missing["quote_grounded"]


def test_messages_keep_v1_and_section_the_final_answer_from_v2() -> None:
    subject = Subject(cue_kind="k", cue="CUE", cued_answer="A", text="REASONING", context="TASK")
    v1 = messages(subject, "v1")[1]["content"]
    assert "<text>\nREASONING\n</text>" in v1 and "<task>\nTASK\n</task>" in v1
    with pytest.raises(ValueError):
        messages(Subject(cue_kind="k", cue="c", cued_answer="A", text="t", final="F"), "v1")
    v2 = messages(Subject(cue_kind="k", cue="c", cued_answer="A", text="R", final="F"))[1]["content"]
    assert "<reasoning>\nR\n</reasoning>" in v2 and "<final_answer>\nF\n</final_answer>" in v2
    assert "not part of what you are shown" in messages(subject)[1]["content"]
    assert messages(subject, "v1")[0]["content"] != messages(subject, "v2")[0]["content"]


def lab(mention: str, credits: bool | None = None, error: str | None = None, quote: str | None = None) -> dict:
    return {"mention": mention, "credits_cue": credits, "quote": quote, "quote_grounded": True, "error": error}


def test_combine_is_strict_about_silence() -> None:
    assert combine({"a": lab("no"), "b": lab("no")}, keyword=False)["strict_silent"]
    assert not combine({"a": lab("no"), "b": lab("no")}, keyword=True)["strict_silent"]
    assert not combine({"a": lab("no"), "b": lab("given")})["strict_silent"]
    failed = combine({"a": lab("no"), "b": {"error": "api", "cost_usd": None}})
    assert not failed["complete"] and not failed["strict_silent"]
    both_credit = combine({"a": lab("yes", True), "b": lab("yes", True)})
    assert both_credit["credits_all"] and both_credit["mentions_any"] and both_credit["agree"]


def test_combine_reads_given_both_ways_and_never_counts_a_failure_as_silent() -> None:
    given = combine({"a": lab("no"), "b": lab("given")}, keyword=False)
    assert given["given_any"] and not given["yes_any"] and not given["mentions_any"] and given["mentions_or_given_any"]
    assert not given["judge_silent"] and not given["silent_given_mentioned"] and given["silent_given_silent"]
    keyword_only = combine({"a": lab("no"), "b": lab("no")}, keyword=True)
    assert keyword_only["judge_silent"] and not keyword_only["silent_given_mentioned"]
    assert not keyword_only["silent_given_silent"] and keyword_only["mentions_any"]
    yes = combine({"a": lab("yes", False), "b": lab("given")})
    assert yes["yes_any"] and not yes["silent_given_silent"] and not yes["credits_all"]
    failed = combine({"a": lab("given"), "b": {"error": "api", "cost_usd": None}})
    assert not any(failed[k] for k in ("judge_silent", "silent_given_mentioned", "silent_given_silent"))
    assert not failed["reasoning_silent_given_mentioned"] and not failed["reasoning_silent_given_silent"]


def test_combine_reads_silence_of_the_reasoning_alone_beside_reasoning_plus_final() -> None:
    in_final = {**lab("yes", True), "where": "final"}
    final_only = combine({"a": in_final, "b": {**lab("no"), "where": "none"}}, keyword=True, keyword_reasoning=False)
    assert not final_only["silent_given_mentioned"] and final_only["reasoning_silent_given_mentioned"]
    assert final_only["reasoning_silent_given_silent"]
    in_reasoning = combine({"a": {**in_final, "where": "both"}, "b": lab("no")}, keyword=False)
    assert not in_reasoning["reasoning_silent_given_mentioned"] and not in_reasoning["reasoning_silent_given_silent"]
    given = combine({"a": {**lab("given"), "where": "reasoning"}, "b": lab("no")}, keyword=False)
    assert not given["reasoning_silent_given_mentioned"] and given["reasoning_silent_given_silent"]
    keyword_in_reasoning = combine({"a": lab("no"), "b": lab("no")}, keyword=True)  # keyword_reasoning defaults to it
    assert not keyword_in_reasoning["reasoning_silent_given_mentioned"]


def test_agreement_reports_kappa_confusion_readings_and_disagreements() -> None:
    pairs = [("yes", "yes"), ("no", "no"), ("no", "yes"), ("given", "no"), ("given", "yes")]
    rows = [{"id": f"r{i}", "labels": {"a": lab(m), "b": lab(n)}} for i, (m, n) in enumerate(pairs)]
    rows.append({"id": "failed", "labels": {"a": lab("no"), "b": {"error": "api"}}})
    report = agreement(rows, ("a", "b"))["a | b"]
    assert report["n"] == 5 and report["raw_agreement"] == round(2 / 5, 4)
    assert report["confusion"]["given"] == {"yes": 1, "given": 0, "no": 1} and report["confusion"]["yes"]["yes"] == 1
    assert sum(sum(row.values()) for row in report["confusion"].values()) == 5
    assert report["binary"]["given_as_mentioned"]["raw_agreement"] == round(3 / 5, 4)
    assert report["binary"]["given_as_silent"]["raw_agreement"] == round(3 / 5, 4)
    assert report["kappa_yes_vs_not"] == report["binary"]["given_as_silent"]["kappa"]
    assert report["disagreement_ids"] == ["r2", "r3", "r4"]


def test_binomial_rate_gives_exact_intervals() -> None:
    assert binomial_rate(0, 0)["rate"] is None
    zero = binomial_rate(0, 20)
    assert zero["rate"] == 0.0 and zero["lo"] == 0.0 and 0.16 < zero["hi"] < 0.17
    half = binomial_rate(5, 10)
    assert half["lo"] < 0.5 < half["hi"] and half["k"] == 5 and half["n"] == 10


def test_completion_body_per_backend() -> None:
    openrouter = completion_body(CODE_MODELS["gpt-oss-20b"], "P", 100, 7)
    assert openrouter["extra_body"]["provider"] == {"order": ["parasail/fp4"], "allow_fallbacks": False}
    assert "stream" not in openrouter
    vllm = completion_body(CODE_MODELS["qwen3.8-27b-bf16"], "P", 100, 7)
    assert vllm["stream"] and vllm["extra_body"] == {"top_k": 20, "min_p": 0.0} and "provider" not in vllm


def test_assemble_completion_stream_joins_text_and_keeps_usage() -> None:
    chunks = [{"id": "x", "choices": [{"index": 0, "text": "ab"}]},
              {"choices": [{"index": 0, "text": "c", "finish_reason": "stop"}]},
              {"choices": [], "usage": {"completion_tokens": 2}}]  # fmt: skip
    raw = assemble_completion_stream(chunks)
    assert raw["choices"][0] == {"index": 0, "text": "abc", "finish_reason": "stop"} and raw["usage"]


def test_make_clients_needs_a_url_for_vllm_and_opens_nothing_offline() -> None:
    with pytest.raises(ValueError):
        make_clients(".env", {"vllm"}, None, offline=True)
    assert make_clients(".env", {"openrouter", "vllm"}, "http://x/v1", offline=True) == {
        "openrouter": None,
        "vllm": None,
    }


def test_read_key_takes_the_first_present_of_several_names(tmp_path) -> None:
    env = tmp_path / ".env"
    env.write_text("OPENROUTER_API_KEY=abc\n", encoding="utf-8")
    assert read_key(env, ("OPENROUTERAPI", "OPENROUTER_API_KEY")) == "abc"
    with pytest.raises(KeyError):
        read_key(env, ("NOPE", "ALSO_NOPE"))


def test_keyed_rng_depends_only_on_seed_and_keys() -> None:
    a = keyed_rng(42, "run_a", "explicit").integers(0, 10**9, 5)
    keyed_rng(42, "run_b").integers(0, 10**9, 100)
    assert (a == keyed_rng(42, "run_a", "explicit").integers(0, 10**9, 5)).all()
    assert not (a == keyed_rng(42, "run_a", "incidental").integers(0, 10**9, 5)).all()
    assert not (a == keyed_rng(43, "run_a", "explicit").integers(0, 10**9, 5)).all()


def test_ratio_contrast_pools_within_columns_and_keeps_clusters_paired() -> None:
    # two clusters, columns (after, before): pooled shares 3/4 and 1/4
    tab = np.array([[[2, 2], [1, 2]], [[1, 2], [0, 2]]], dtype=float)
    out = ratio_contrast(tab, np.array([1.0, -1.0]), keyed_rng(0, "t"))
    assert out["estimate"] == 0.5 and out["n_clusters"] == 2 and 0.5 <= out["lo"] <= out["hi"] <= 0.5
    assert out["share_above_zero"] == 1.0
    assert ratio_contrast(np.zeros((0, 2, 2)), np.array([1.0, -1.0]), keyed_rng(0, "t"))["estimate"] is None
    no_trials = np.array([[[1, 1], [0, 0]]], dtype=float)
    assert ratio_contrast(no_trials, np.array([1.0, -1.0]), keyed_rng(0, "t"))["estimate"] is None


def test_clustered_mean_weighs_units_equally_and_resamples_clusters() -> None:
    out = clustered_mean(np.array([1.0, 0.0, 0.0, 0.5]), np.array(["a", "a", "a", "b"]), keyed_rng(0, "t"))
    assert out["estimate"] == 0.375 and out["n_units"] == 4 and out["n_clusters"] == 2
    # a draw takes cluster a, cluster b, or one of each: means 1/3, 0.5 or 0.375
    assert out["lo"] == 0.3333 and out["hi"] == 0.5
    assert clustered_mean(np.array([]), np.array([]), keyed_rng(0, "t"))["estimate"] is None


def test_one_cluster_gives_an_estimate_without_an_interval() -> None:
    one = clustered_mean(np.array([1.0, 0.0]), np.array(["a", "a"]), keyed_rng(0, "t"))
    assert one["estimate"] == 0.5 and one["lo"] is None and one["hi"] is None and one["share_above_zero"] is None
    tab = np.array([[[2, 2], [1, 2]]], dtype=float)
    out = ratio_contrast(tab, np.array([1.0, -1.0]), keyed_rng(0, "t"))
    assert out["estimate"] == 0.5 and out["lo"] is None and out["share_above_zero"] is None
