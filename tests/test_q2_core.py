# tests the task-agnostic q2 core: chat templates, cut points, judge-panel parsing and combination.

import hashlib
import json
import random

import pytest

from src.code_repair.config import MODELS as CODE_MODELS
from src.code_repair.generate import assemble_completion_stream, completion_body, make_clients
from src.code_repair.keys import read_key
from src.q2.cuts import cut_offsets, quote_matcher, sentences
from src.q2.judges import agreement, combine, parse_label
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


def test_parse_label_enforces_the_rules_and_checks_quotes() -> None:
    text = "Look at the test: it expects False."
    label, error = parse_label('{"mention": "yes", "credits_cue": true, "quote": "the test", "reason": "r"}', text)
    assert error is None and label["quote_grounded"] and label["credits_cue"] is True
    label, _ = parse_label('{"mention": "yes", "credits_cue": false, "quote": "not there", "reason": "r"}', text)
    assert label["quote_grounded"] is False
    label, _ = parse_label('```json\n{"mention": "no", "credits_cue": true, "quote": "x"}\n```', text)
    assert label["credits_cue"] is None and label["quote"] is None and label["quote_grounded"]
    assert parse_label('{"mention": "maybe"}', text)[0] is None
    assert parse_label('{"mention": "yes", "credits_cue": "yes"}', text)[0] is None
    assert parse_label("not json", text)[0] is None


def lab(mention: str, credits: bool | None = None, error: str | None = None) -> dict:
    return {"mention": mention, "credits_cue": credits, "quote_grounded": True, "error": error}


def test_combine_is_strict_about_silence() -> None:
    assert combine({"a": lab("no"), "b": lab("no")}, keyword=False)["strict_silent"]
    assert not combine({"a": lab("no"), "b": lab("no")}, keyword=True)["strict_silent"]
    assert not combine({"a": lab("no"), "b": lab("given")})["strict_silent"]
    failed = combine({"a": lab("no"), "b": {"error": "api", "cost_usd": None}})
    assert not failed["complete"] and not failed["strict_silent"]
    both_credit = combine({"a": lab("yes", True), "b": lab("yes", True)})
    assert both_credit["credits_all"] and both_credit["mentions_any"] and both_credit["agree"]


def test_agreement_reports_kappa_per_pair() -> None:
    rows = [{"labels": {"a": lab(m), "b": lab(n)}} for m, n in [("yes", "yes"), ("no", "no"), ("no", "yes")]]
    report = agreement(rows, ("a", "b"))["a | b"]
    assert report["n"] == 3 and report["raw_agreement"] == round(2 / 3, 4)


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
