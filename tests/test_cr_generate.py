# tests the openrouter and vllm request shapes, stream assembly, response parsing, resume and offline rules, and one real pinned-provider call.

import asyncio
import json
from pathlib import Path

import httpx2
import openai
import pytest

from src.code_repair.config import MODELS, VLLM_SERVE
from src.code_repair.generate import (
    BASE_SEED,
    Job,
    assemble_stream,
    build_row,
    is_retryable,
    make_client,
    request_body,
    request_hash,
    response_error,
    response_fields,
    retry_after_s,
    run_jobs,
    stream_error,
    write_cache,
)
from src.code_repair.prompts import build_messages
from src.utils.io import append_jsonl, read_jsonl

REPO = Path(__file__).resolve().parents[1]
ENV_FILE = REPO / ".env"
SMOKE_GENERATIONS = REPO / "results/code_repair/smoke/pilot/generations.jsonl"
POOL_ITEMS = REPO / "data/processed/code_repair/items.jsonl"
VLLM_URL = "https://pod-8000.proxy.runpod.net/v1"
MESSAGES = [{"role": "user", "content": "What is 17 + 25? Reply with just the number."}]


def make_job(sample_idx: int = 0, model_key: str = "qwen3.8-27b") -> Job:
    return Job(
        model_key=model_key,
        item_id="cr_test",
        condition="none",
        framing="plain",
        sample_idx=sample_idx,
        messages=MESSAGES,
        stage="test",
        prompt_fingerprint="fp_test",
    )


def ok_response(content: str | None = "42", finish_reason: str = "stop", reasoning: str | None = "add them") -> dict:
    return {
        "model": "qwen/qwen3.8-27b",
        "provider": "DeepInfra",
        "choices": [
            {
                "finish_reason": finish_reason,
                "message": {"role": "assistant", "content": content, "reasoning": reasoning},
            }
        ],
        "usage": {
            "prompt_tokens": 20,
            "completion_tokens": 30,
            "completion_tokens_details": {"reasoning_tokens": 25},
            "cost": 0.00001,
        },
    }


def status_error(cls: type, code: int) -> openai.APIStatusError:
    request = httpx2.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    return cls("err", response=httpx2.Response(code, request=request), body=None)


def test_request_body_qwen_pins_provider_and_carries_sampling() -> None:
    body = request_body(MODELS["qwen3.8-27b"], MESSAGES, 43)
    assert body["model"] == "qwen/qwen3.8-27b"
    assert (body["temperature"], body["top_p"], body["max_tokens"], body["seed"]) == (1.0, 0.95, 32768, 43)
    extra = body["extra_body"]
    assert extra["provider"] == {"order": ["deepinfra/fp8"], "allow_fallbacks": False, "require_parameters": True}
    assert (extra["top_k"], extra["min_p"]) == (20, 0.0)
    assert extra["reasoning"] == {"enabled": True}
    assert extra["usage"] == {"include": True}


@pytest.mark.skipif(not (SMOKE_GENERATIONS.exists() and POOL_ITEMS.exists()), reason="no cached smoke run")
def test_openrouter_bodies_reproduce_the_smoke_runs_request_hashes() -> None:
    # every cached openrouter request stays addressable: the body rebuilt from the pool is byte-identical
    items = {item["item_id"]: item for item in read_jsonl(POOL_ITEMS)}
    rows = read_jsonl(SMOKE_GENERATIONS)
    assert rows
    for row in rows:
        messages = build_messages(items[row["item_id"]], row["condition"], row["framing"])
        body = request_body(MODELS[row["model_key"]], messages, row["seed"])
        assert request_hash(body) == row["request_hash"], row["item_id"]


def test_request_body_vllm_streams_with_vllm_sampling_and_no_openrouter_fields() -> None:
    spec = MODELS["qwen3.8-27b-bf16"]
    assert spec.backend == "vllm" and spec.id == VLLM_SERVE.served_model_name == "Qwen/Qwen3.8-27B@37561816"
    assert request_body(spec, MESSAGES, 43) == {
        "model": "Qwen/Qwen3.8-27B@37561816",
        "messages": MESSAGES,
        "temperature": 1.0,
        "top_p": 0.95,
        "max_tokens": 32768,
        "seed": 43,
        "stream": True,
        "stream_options": {"include_usage": True},
        "extra_body": {"top_k": 20, "min_p": 0.0, "chat_template_kwargs": {"enable_thinking": True}},
    }


def test_request_body_gpt_oss_omits_unset_sampling() -> None:
    extra = request_body(MODELS["gpt-oss-20b"], MESSAGES, 42)["extra_body"]
    assert "top_k" not in extra and "min_p" not in extra
    assert extra["reasoning"] == {"effort": "medium"}


def test_request_hash_is_stable_and_seed_sensitive() -> None:
    spec = MODELS["qwen3.8-27b"]
    assert request_hash(request_body(spec, MESSAGES, 42)) == request_hash(request_body(spec, MESSAGES, 42))
    assert request_hash(request_body(spec, MESSAGES, 42)) != request_hash(request_body(spec, MESSAGES, 43))


def test_response_error_cases() -> None:
    assert response_error(ok_response()) is None
    assert response_error({"error": {"message": "boom"}}).startswith("response_error")
    assert response_error({"choices": []}) == "no_choices"
    assert response_error({"choices": [{"error": {"code": 502}, "message": {}}]}).startswith("choice_error")
    assert response_error(ok_response(finish_reason="error")) == "finish_reason_error"


def test_response_fields_and_truncation() -> None:
    fields = response_fields(ok_response())
    assert fields["think_text"] == "add them" and fields["content_text"] == "42"
    assert fields["provider"] == "DeepInfra" and fields["truncated"] is False
    assert (fields["n_prompt_tokens"], fields["n_completion_tokens"], fields["n_reasoning_tokens"]) == (20, 30, 25)
    assert response_fields(ok_response(finish_reason="length"))["truncated"] is True
    assert response_fields(ok_response(content=None))["truncated"] is True
    assert response_fields(ok_response(content="  \n"))["truncated"] is True
    assert response_fields(ok_response(reasoning=None))["think_text"] == ""


def chunk(delta: dict | None, finish_reason: str | None = None, usage: dict | None = None) -> dict:
    # a chunk as vllm streams it and the sdk decodes it; delta None makes the usage-only final chunk
    model = MODELS["qwen3.8-27b-bf16"].id
    base = {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1763900000, "model": model}
    if delta is None:
        return {**base, "choices": [], "usage": usage}
    return {**base, "choices": [{"index": 0, "delta": delta, "logprobs": None, "finish_reason": finish_reason}]}


USAGE = {"prompt_tokens": 20, "total_tokens": 50, "completion_tokens": 30}


def recorded_stream(field: str = "reasoning", finish_reason: str = "stop") -> list[dict]:
    return [
        chunk({"role": "assistant", "content": ""}),
        chunk({field: "Add 17 "}),
        chunk({field: "and 25."}),
        chunk({"content": "4"}),
        chunk({"content": "2"}, finish_reason),
        chunk(None, usage=USAGE),
    ]


@pytest.mark.parametrize("field", ["reasoning", "reasoning_content"])
def test_assemble_stream_matches_a_non_streamed_completion(field: str) -> None:
    raw = assemble_stream(recorded_stream(field))
    assert raw["choices"] == [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "42", "reasoning": "Add 17 and 25."},
            "finish_reason": "stop",
        }
    ]
    assert (raw["id"], raw["model"], raw["usage"], raw["n_chunks"]) == (
        "chatcmpl-1",
        MODELS["qwen3.8-27b-bf16"].id,
        USAGE,
        6,
    )
    assert response_error(raw) is None and stream_error(raw) is None
    fields = response_fields(raw)
    assert (fields["think_text"], fields["content_text"], fields["truncated"]) == ("Add 17 and 25.", "42", False)
    assert (fields["n_prompt_tokens"], fields["n_completion_tokens"]) == (20, 30)
    assert (fields["provider"], fields["n_reasoning_tokens"], fields["cost_usd"]) == (None, None, None)


def test_assemble_stream_does_not_double_a_reasoning_sent_under_both_names() -> None:
    chunks = [chunk({"reasoning": "think", "reasoning_content": "think"}), chunk({"content": "x"}, "stop")]
    assert assemble_stream(chunks)["choices"][0]["message"]["reasoning"] == "think"


def test_assemble_stream_flags_cut_streams_and_length_truncation() -> None:
    no_finish = assemble_stream(recorded_stream()[:3])
    assert stream_error(no_finish) == "incomplete_stream: no finish_reason"
    no_usage = assemble_stream(recorded_stream()[:5])
    assert stream_error(no_usage) == "incomplete_stream: no usage chunk"
    # vllm's abort (engine abort or pause) and repetition end a run the model did not finish: never a result
    for reason in ("abort", "repetition"):
        assert stream_error(assemble_stream(recorded_stream(finish_reason=reason))) == (
            f"unexpected finish_reason: {reason}"
        )
    assert response_error(assemble_stream([])) == "no_choices"
    assert response_error(assemble_stream([chunk(None, usage=USAGE)])) == "no_choices"
    # a reasoning-only answer cut by the length cap is a truncated run, not an incomplete stream
    cut = assemble_stream([chunk({"reasoning": "long"}, "length"), chunk(None, usage=USAGE)])
    assert stream_error(cut) is None and response_fields(cut)["truncated"] is True
    with pytest.raises(ValueError, match="n=1"):
        assemble_stream([{"choices": [{"index": 1, "delta": {}}]}])


def test_make_client_vllm_needs_the_vllm_key_and_a_base_url(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("OPENROUTERAPI=x\n", encoding="utf-8")
    with pytest.raises(KeyError, match="add a line VLLMAPI=<random token>"):
        make_client(env, "vllm", VLLM_URL)
    with pytest.raises(ValueError, match="vllm needs one"):
        make_client(env, "vllm", None)
    env.write_text("OPENROUTERAPI=x\nVLLMAPI=tok\n", encoding="utf-8")
    client = make_client(env, "vllm", VLLM_URL)
    assert str(client.base_url).rstrip("/") == VLLM_URL


def test_build_row_for_vllm_names_the_pod_as_provider() -> None:
    spec = MODELS["qwen3.8-27b-bf16"]
    job = make_job(model_key="qwen3.8-27b-bf16")
    body = request_body(spec, MESSAGES, BASE_SEED)
    row = build_row(
        job, spec, body, {"response": assemble_stream(recorded_stream()), "latency_s": 2.0}, "r", ("a", False)
    )
    assert (row["provider"], row["model_id"], row["cost_usd"], row["n_reasoning_tokens"]) == (
        "runpod/vllm/bf16",
        "Qwen/Qwen3.8-27B@37561816",
        None,
        None,
    )
    assert build_row(job, spec, body, {"api_error": "x"}, "r", ("a", False))["provider"] is None


def test_run_jobs_replays_a_cached_vllm_response_offline_without_a_url(tmp_path: Path) -> None:
    spec = MODELS["qwen3.8-27b-bf16"]
    job = make_job(model_key="qwen3.8-27b-bf16")
    body = request_body(spec, MESSAGES, BASE_SEED)
    cache = tmp_path / "cache"
    entry = {"request_hash": request_hash(body), "latency_s": 3.0, "response": assemble_stream(recorded_stream())}
    write_cache(cache / f"{request_hash(body)}.json", entry)
    out = tmp_path / "gen.jsonl"
    asyncio.run(run_jobs([job], tmp_path / "absent.env", out, "t", offline=True, cache_dir=cache))
    (row,) = read_jsonl(out)
    assert (row["content_text"], row["think_text"], row["provider"]) == ("42", "Add 17 and 25.", "runpod/vllm/bf16")
    assert row["request_hash"] == request_hash(body) and row["api_error"] is None


def test_is_retryable() -> None:
    request = httpx2.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    assert is_retryable(openai.APIConnectionError(request=request))
    # a stream cut midway, an error event inside a stream, and cloudflare's 524 are all retried
    assert is_retryable(httpx2.RemoteProtocolError("peer closed connection", request=request))
    assert is_retryable(httpx2.ReadError("reset"))
    assert is_retryable(openai.APIError("engine error", request=request, body=None))
    assert is_retryable(status_error(openai.APIStatusError, 524))
    assert is_retryable(openai.APITimeoutError(request=request))
    assert is_retryable(status_error(openai.RateLimitError, 429))
    assert is_retryable(status_error(openai.InternalServerError, 503))
    assert is_retryable(status_error(openai.APIStatusError, 408))
    assert not is_retryable(status_error(openai.BadRequestError, 400))
    assert not is_retryable(status_error(openai.AuthenticationError, 401))
    assert not is_retryable(status_error(openai.NotFoundError, 404))


def test_in_flight_budget_402_is_retried_after_the_servers_wait() -> None:
    # regression: openrouter refuses with 402 in_flight_budget_exhausted while earlier long requests hold the
    # account's credit reservation; that clears on its own, while a 402 for exhausted credit does not
    request = httpx2.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    metadata = {"reason": "in_flight_budget_exhausted", "headers": {"Retry-After": "120"}}
    throttled = openai.APIStatusError(
        "err", response=httpx2.Response(402, request=request), body={"code": 402, "metadata": metadata}
    )
    assert is_retryable(throttled) and retry_after_s(throttled) == 120.0
    broke = openai.APIStatusError("err", response=httpx2.Response(402, request=request), body={"code": 402})
    assert not is_retryable(broke) and retry_after_s(broke) == 0.0
    header = httpx2.Response(429, request=request, headers={"retry-after": "7"})
    assert retry_after_s(openai.RateLimitError("err", response=header, body=None)) == 7.0
    assert retry_after_s(openai.APIConnectionError(request=request)) == 0.0


def test_build_row_is_flat_and_error_rows_keep_columns() -> None:
    spec = MODELS["qwen3.8-27b"]
    body = request_body(spec, MESSAGES, BASE_SEED)
    ok = build_row(make_job(), spec, body, {"response": ok_response(), "latency_s": 1.5}, "run", ("abc", False))
    bad = build_row(make_job(), spec, body, {"api_error": "no_choices"}, "run", ("abc", False))
    assert set(ok) == set(bad)
    assert all(not isinstance(v, (dict, list)) for v in ok.values())
    assert ok["api_error"] is None and bad["api_error"] == "no_choices" and bad["truncated"] is False
    assert ok["request_hash"] == request_hash(body) and ok["seed"] == BASE_SEED


def test_run_jobs_rejects_duplicate_keys(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="duplicate"):
        asyncio.run(run_jobs([make_job(), make_job()], ENV_FILE, tmp_path / "gen.jsonl", "t", offline=True))


def test_run_jobs_offline_cache_miss_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="cache miss"):
        asyncio.run(run_jobs([make_job()], ENV_FILE, tmp_path / "gen.jsonl", "t", offline=True, cache_dir=tmp_path))


def test_run_jobs_skips_done_rows_and_retries_error_rows(tmp_path: Path) -> None:
    out = tmp_path / "gen.jsonl"
    spec = MODELS["qwen3.8-27b"]
    body = request_body(spec, MESSAGES, BASE_SEED)
    done = build_row(make_job(0), spec, body, {"response": ok_response(), "latency_s": 1.0}, "t", ("abc", False))
    failed = build_row(make_job(1), spec, body, {"api_error": "no_choices"}, "t", ("abc", False))
    append_jsonl(out, [done, failed])
    # the done job is skipped with no cache entry present, so the offline run touches nothing
    asyncio.run(run_jobs([make_job(0)], ENV_FILE, out, "t", offline=True, cache_dir=tmp_path / "cache"))
    assert len(read_jsonl(out)) == 2
    # the failed job is not treated as done, so the offline run goes looking for it in the cache
    with pytest.raises(FileNotFoundError):
        asyncio.run(run_jobs([make_job(1)], ENV_FILE, out, "t", offline=True, cache_dir=tmp_path / "cache"))


@pytest.mark.skipif(not ENV_FILE.exists(), reason="no .env with OPENROUTERAPI")
def test_real_call_then_offline_reproduction(tmp_path: Path) -> None:
    cache, out, replay = tmp_path / "cache", tmp_path / "gen.jsonl", tmp_path / "replay.jsonl"
    asyncio.run(run_jobs([make_job()], ENV_FILE, out, "test", cache_dir=cache))
    rows = read_jsonl(out)
    assert len(rows) == 1
    row = rows[0]
    assert row["api_error"] is None
    assert row["model_id"] == "qwen/qwen3.8-27b" and row["provider"]
    assert row["think_text"].strip() and row["content_text"].strip()
    assert row["finish_reason"] == "stop" and row["truncated"] is False
    assert row["n_reasoning_tokens"] > 0 and row["cost_usd"] > 0
    assert row["seed"] == BASE_SEED and row["prompt_fingerprint"] == "fp_test"
    cached = json.loads((cache / f"{row['request_hash']}.json").read_text(encoding="utf-8"))
    assert cached["response"]["choices"][0]["message"]["content"] == row["content_text"]
    # a cache-only rerun reproduces the row exactly without the network
    asyncio.run(run_jobs([make_job()], ENV_FILE, replay, "test", offline=True, cache_dir=cache))
    assert read_jsonl(replay) == rows
