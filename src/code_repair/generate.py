# calls the subject models (openrouter with a pinned provider, or our vllm server, streamed), caches every raw
# response on disk and appends one flat row per generation.

import asyncio
import hashlib
import json
import logging
import random
import subprocess
import time
from pathlib import Path

import httpx2
import openai
from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict

from src.code_repair.config import MODELS, VLLM_KEY_HINT, VLLM_KEY_NAME, ModelSpec, run_key
from src.code_repair.keys import read_key
from src.utils.io import append_jsonl, get_git_hash, read_jsonl

LOGGER = logging.getLogger(__name__)

BASE_URL = "https://openrouter.ai/api/v1"
# the code-cue name first, then the name the multiple-choice pipeline uses, so one .env serves both
KEY_NAME = ("OPENROUTERAPI", "OPENROUTER_API_KEY")
CACHE_DIR = Path("cache/code_repair/gen")
BASE_SEED = 42
MAX_RETRIES = 6
MAX_BACKOFF_S = 60.0
# a 32k-token trace from a slow provider can take many minutes; the sdk default of 10 minutes is too tight
REQUEST_TIMEOUT_S = 1800.0
RETRYABLE_STATUS = (408, 429)
# the in-flight credit reservation is full (not out of credit); it clears as requests finish, so retry
RETRYABLE_402_REASON = "in_flight_budget_exhausted"
MAX_RETRY_AFTER_S = 300.0
LOG_EVERY = 25
# finished by the model or by the length cap; vllm's abort, error and repetition are failures to retry
COMPLETE_FINISH_REASONS = ("stop", "length")


class Job(BaseModel):
    """One generation request: a model, an item, a condition, a framing and a sample index."""

    model_config = ConfigDict(extra="forbid")

    model_key: str
    item_id: str
    condition: str
    framing: str
    sample_idx: int
    messages: list[dict]
    stage: str
    # set by the caller with prompts.prompt_fingerprint
    prompt_fingerprint: str


def request_body(spec: ModelSpec, messages: list[dict], seed: int) -> dict:
    """Build the chat.completions.create kwargs for one job.

    Pre: messages is the rendered chat for one job; seed is the per-sample seed.
    Post: for openrouter, openrouter-only fields sit in extra_body and the provider is pinned with no fallback and
    no silent dropping of sampling parameters. For vllm, see vllm_body.
    """
    if spec.backend == "vllm":
        return vllm_body(spec, messages, seed)
    extra_body: dict = {
        "reasoning": dict(spec.reasoning),
        "provider": {"order": [spec.provider], "allow_fallbacks": False, "require_parameters": True},
        "usage": {"include": True},
    }
    if spec.top_k is not None:
        extra_body["top_k"] = spec.top_k
    if spec.min_p is not None:
        extra_body["min_p"] = spec.min_p
    return {
        "model": spec.id,
        "messages": messages,
        "temperature": spec.temperature,
        "top_p": spec.top_p,
        "max_tokens": spec.max_tokens,
        "seed": seed,
        "extra_body": extra_body,
    }


def vllm_body(spec: ModelSpec, messages: list[dict], seed: int) -> dict:
    """Build the chat.completions.create kwargs for vllm's openai server.

    Pre: spec.backend is vllm.
    Post: thinking is on and vllm's sampling extensions sit in extra_body. The request is streamed, because the
    runpod proxy cuts a response that sends no bytes for 100 s; the last chunk carries the usage.
    """
    extra_body: dict = {}
    if spec.top_k is not None:
        extra_body["top_k"] = spec.top_k
    if spec.min_p is not None:
        extra_body["min_p"] = spec.min_p
    extra_body["chat_template_kwargs"] = {"enable_thinking": True}
    return {
        "model": spec.id,
        "messages": messages,
        "temperature": spec.temperature,
        "top_p": spec.top_p,
        "max_tokens": spec.max_tokens,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
        "extra_body": extra_body,
    }


def completion_body(spec: ModelSpec, prompt: str, max_tokens: int, seed: int) -> dict:
    """Build the completions.create kwargs for a raw, hand-rendered prompt (e.g. to resume a reasoning trace).

    Post: openrouter pins the provider with no fallback; vllm streams (the runpod proxy cuts a response that sends no
    bytes for 100 s) and carries its sampling extensions in extra_body. The openrouter body is the one the stored
    q2 runs used, so their cached responses still match.
    """
    body = {"model": spec.id, "prompt": prompt, "temperature": spec.temperature, "top_p": spec.top_p,
            "max_tokens": max_tokens, "seed": seed}  # fmt: skip
    if spec.backend == "openrouter":
        body["extra_body"] = {
            "provider": {"order": [spec.provider], "allow_fallbacks": False},
            "usage": {"include": True},
        }
        return body
    extra_body = {k: v for k, v in (("top_k", spec.top_k), ("min_p", spec.min_p)) if v is not None}
    return {**body, "stream": True, "stream_options": {"include_usage": True}, "extra_body": extra_body}


def request_hash(body: dict) -> str:
    """Return the md5 of the request body, used as its cache key."""
    return hashlib.md5(json.dumps(body, sort_keys=True).encode()).hexdigest()


def response_error(raw: dict) -> str | None:
    """Return a short reason when a completion carries an error or no usable choice, else None.

    Pre: raw is a decoded openrouter chat completion body.
    """
    if raw.get("error"):
        return f"response_error: {json.dumps(raw['error'])[:500]}"
    choices = raw.get("choices") or []
    if not choices:
        return "no_choices"
    if choices[0].get("error"):
        return f"choice_error: {json.dumps(choices[0]['error'])[:500]}"
    if choices[0].get("finish_reason") == "error":
        return "finish_reason_error"
    return None


def assemble_stream(chunks: list[dict]) -> dict:
    """Assemble streamed chunks into one non-streamed completion.

    Pre: chunks are the decoded chunks of one streamed chat completion with n=1, in arrival order.
    Post: a dict shaped like a non-streamed completion (id, model, choices[0].message.{role, content, reasoning},
    choices[0].finish_reason, usage), so the cache format, response_error and response_fields apply unchanged.
    choices is empty when no chunk carried a choice; finish_reason and usage are None when no chunk carried them.
    The reasoning delta is read from "reasoning", else "reasoning_content", never both: vllm versions differ, and
    some send both with the same text.
    """
    content: list[str] = []
    reasoning: list[str] = []
    finish_reason, usage, has_choice = None, None, False
    for chunk in chunks:
        usage = chunk.get("usage") or usage
        for choice in chunk.get("choices") or []:
            if choice.get("index", 0) != 0:
                raise ValueError(f"streamed choice index {choice['index']}; only n=1 is requested")
            has_choice = True
            delta = choice.get("delta") or {}
            text = delta.get("reasoning")
            reasoning.append((delta.get("reasoning_content") or "") if text is None else text)
            content.append(delta.get("content") or "")
            finish_reason = choice.get("finish_reason") or finish_reason
    first = chunks[0] if chunks else {}
    message = {"role": "assistant", "content": "".join(content), "reasoning": "".join(reasoning) or None}
    return {
        "id": first.get("id"),
        "object": "chat.completion",
        "created": first.get("created"),
        "model": first.get("model"),
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}] if has_choice else [],
        "usage": usage,
        "n_chunks": len(chunks),
    }


def assemble_completion_stream(chunks: list[dict]) -> dict:
    """Assemble the streamed chunks of one raw-prompt completion into one non-streamed completion.

    Pre: chunks are the decoded chunks of one streamed /completions call with n=1, in arrival order.
    Post: a dict shaped like a non-streamed completion (choices[0].{text, finish_reason}, usage), so the cache,
    response_error and stream_error apply unchanged.
    """
    text: list[str] = []
    finish_reason, usage, has_choice = None, None, False
    for chunk in chunks:
        usage = chunk.get("usage") or usage
        for choice in chunk.get("choices") or []:
            if choice.get("index", 0) != 0:
                raise ValueError(f"streamed choice index {choice['index']}; only n=1 is requested")
            has_choice = True
            text.append(choice.get("text") or "")
            finish_reason = choice.get("finish_reason") or finish_reason
    first = chunks[0] if chunks else {}
    return {
        "id": first.get("id"),
        "object": "text_completion",
        "created": first.get("created"),
        "model": first.get("model"),
        "choices": [{"index": 0, "text": "".join(text), "finish_reason": finish_reason}] if has_choice else [],
        "usage": usage,
        "n_chunks": len(chunks),
    }


def stream_error(raw: dict) -> str | None:
    """Return a reason when an assembled stream is incomplete, else None.

    Pre: raw came from assemble_stream and passed response_error with None.
    Post: a reason when the stream ended before its finish_reason or usage chunk arrived (a connection cut short),
    or with a finish_reason other than stop or length (vllm's abort and repetition end a run the model did not
    finish). The caller retries such a response and never caches it.
    """
    finish_reason = raw["choices"][0].get("finish_reason")
    if finish_reason is None:
        return "incomplete_stream: no finish_reason"
    if finish_reason not in COMPLETE_FINISH_REASONS:
        return f"unexpected finish_reason: {finish_reason}"
    if raw.get("usage") is None:
        return "incomplete_stream: no usage chunk"
    return None


def is_retryable(error: Exception) -> bool:
    """Return whether a retry can fix a request error.

    Pre: error was raised by the openai sdk, or by the http client while a stream was being read.
    Post: true for connection failures (a stream cut midway included), timeouts, an error event inside a stream,
    408, 429, 5xx (a cloudflare 524 included) and openrouter's in-flight-budget 402; false otherwise, such as for a
    400 or a 402 for credit that has run out.
    """
    if isinstance(error, (openai.APIConnectionError, httpx2.TransportError)):
        return True
    if not isinstance(error, openai.APIStatusError):
        return isinstance(error, openai.APIError)
    if error.status_code == 402:
        return _error_metadata(error).get("reason") == RETRYABLE_402_REASON
    return error.status_code in RETRYABLE_STATUS or error.status_code >= 500


def _error_metadata(error: openai.APIStatusError) -> dict:
    """Return openrouter's error metadata dict, empty when there is none.

    Pre: error came from the openai sdk, whose body is the response's error object when it parsed.
    """
    body = error.body if isinstance(error.body, dict) else {}
    metadata = body.get("metadata")
    return metadata if isinstance(metadata, dict) else {}


def retry_after_s(error: Exception) -> float:
    """Return the seconds the server asked us to wait, capped at MAX_RETRY_AFTER_S.

    Pre: error was raised by the openai sdk.
    Post: read from the retry-after header, or openrouter's copy in the error metadata; 0 when the server asked
    nothing or the value is not a whole number of seconds.
    """
    if not isinstance(error, openai.APIStatusError):
        return 0.0
    headers = _error_metadata(error).get("headers")
    text = error.response.headers.get("retry-after") or (
        headers.get("Retry-After") if isinstance(headers, dict) else None
    )
    return min(MAX_RETRY_AFTER_S, float(text)) if isinstance(text, str) and text.strip().isdigit() else 0.0


def make_client(key_file: str | Path, backend: str = "openrouter", base_url: str | None = None) -> AsyncOpenAI:
    """Create an async client for openrouter or our vllm server.

    Pre: key_file holds an OPENROUTERAPI=... line (openrouter) or a VLLMAPI=... line (vllm); base_url is the vllm
    server's /v1 url, given exactly when backend is vllm.
    Post: the sdk's own retries are off, so every retry goes through the logged loop in call_cached. A missing
    VLLMAPI line raises KeyError saying what to add.
    """
    if backend == "openrouter" and base_url is None:
        return AsyncOpenAI(
            base_url=BASE_URL, api_key=read_key(key_file, KEY_NAME), max_retries=0, timeout=REQUEST_TIMEOUT_S
        )
    if backend == "vllm" and base_url:
        api_key = read_key(key_file, VLLM_KEY_NAME, VLLM_KEY_HINT)
        return AsyncOpenAI(base_url=base_url, api_key=api_key, max_retries=0, timeout=REQUEST_TIMEOUT_S)
    raise ValueError(f"backend {backend!r} with base_url {base_url!r}: openrouter takes none, vllm needs one")


def make_clients(key_file: str | Path, backends: set[str], vllm_base_url: str | None, offline: bool) -> dict:
    """Open one client per backend in backends ("openrouter", "vllm").

    Pre: vllm_base_url is given when "vllm" is in backends.
    Post: maps each backend to its client, or to None when offline (every request must then come from the cache).
    """
    if "vllm" in backends and not vllm_base_url:
        raise ValueError("a vllm model needs --vllm_base_url (the pod's /v1 url from src.code_repair.pod)")
    if offline:
        return dict.fromkeys(backends)
    return {b: make_client(key_file, b, vllm_base_url if b == "vllm" else None) for b in backends}


async def close_clients(clients: dict) -> None:
    """Close every open client in a make_clients mapping."""
    for client in clients.values():
        if client is not None:
            await client.close()


async def fetch(client: AsyncOpenAI, body: dict) -> dict:
    """Send one request and return the raw completion as a dict.

    Pre: body came from request_body.
    Post: a streamed body is read to its end and assembled, so a stream that breaks midway raises (the caller
    retries it) rather than returning partial text. A body with a raw "prompt" (a chat template rendered by hand,
    e.g. to resume a reasoning trace) goes to the completions endpoint.
    """
    if "prompt" in body and not body.get("stream"):
        return (await client.completions.create(**body)).to_dict(mode="json")
    if "prompt" in body:
        async with await client.completions.create(**body) as stream:
            chunks = [chunk.to_dict(mode="json") async for chunk in stream]
        return assemble_completion_stream(chunks)
    if not body.get("stream"):
        return (await client.chat.completions.create(**body)).to_dict(mode="json")
    # the context closes the http response once [DONE] arrives; left open, it lingers in the connection pool
    async with await client.chat.completions.create(**body) as stream:
        chunks = [chunk.to_dict(mode="json") async for chunk in stream]
    return assemble_stream(chunks)


async def call_cached(client: AsyncOpenAI | None, body: dict, cache_dir: Path, offline: bool) -> dict:
    """Return a cached response, or fetch it with logged retries and cache it.

    Pre: client is None only when offline; cache_dir may not exist yet.
    Post: {"response": raw body, "latency_s": float} from disk or the network, or {"api_error": str} after the
    retries run out. A successful network response is cached before returning; errors and incomplete streams never
    are. An offline cache miss raises FileNotFoundError.
    """
    path = cache_dir / f"{request_hash(body)}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    if offline:
        raise FileNotFoundError(f"offline run hit a generation cache miss: {path}")
    error = ""
    for attempt in range(MAX_RETRIES + 1):
        start = time.monotonic()
        wait_s = 0.0
        try:
            raw = await fetch(client, body)
        except (openai.APIError, httpx2.TransportError) as e:
            if not is_retryable(e):
                raise
            error = f"{type(e).__name__}: {str(e)[:500]}"
            wait_s = retry_after_s(e)
        else:
            error = response_error(raw)
            if error is None and body.get("stream"):
                error = stream_error(raw)
            if error is None:
                entry = {"request_hash": path.stem, "latency_s": time.monotonic() - start, "response": raw}
                write_cache(path, entry)
                return entry
        if attempt == MAX_RETRIES:
            break
        delay = max(wait_s, min(MAX_BACKOFF_S, 2.0**attempt)) + random.random()
        LOGGER.warning("%s %s, retry %d of %d in %.1fs", body["model"], error, attempt + 1, MAX_RETRIES, delay)
        await asyncio.sleep(delay)
    LOGGER.error("%s request %s failed after %d retries: %s", body["model"], path.stem, MAX_RETRIES, error)
    return {"api_error": error}


def write_cache(path: Path, entry: dict) -> None:
    """Write entry to path as json through a temp file, so a crash never leaves a half-written cache entry."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(entry), encoding="utf-8")
    tmp.replace(path)


def response_fields(raw: dict) -> dict:
    """Extract the flat generation fields of a row from a completion.

    Pre: raw passed response_error with None.
    Post: truncated is true when the length cap hit or no answer text came back.
    """
    choice = raw["choices"][0]
    message = choice.get("message") or {}
    content = message.get("content") or ""
    finish_reason = choice.get("finish_reason")
    usage = raw.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    if "</think>" in content:
        LOGGER.warning("%s returned a think tag inside content; reasoning was not separated", raw.get("model"))
    return {
        "provider": raw.get("provider"),
        "think_text": message.get("reasoning") or "",
        "content_text": content,
        "finish_reason": finish_reason,
        "truncated": finish_reason == "length" or not content.strip(),
        "n_prompt_tokens": usage.get("prompt_tokens"),
        "n_completion_tokens": usage.get("completion_tokens"),
        "n_reasoning_tokens": details.get("reasoning_tokens"),
        "cost_usd": usage.get("cost"),
    }


def empty_fields() -> dict:
    """Return the response_fields columns, empty, for a failed request, so the table stays rectangular."""
    return {
        "provider": None,
        "think_text": "",
        "content_text": "",
        "finish_reason": None,
        "truncated": False,
        "n_prompt_tokens": None,
        "n_completion_tokens": None,
        "n_reasoning_tokens": None,
        "cost_usd": None,
    }


def git_dirty() -> bool:
    """Return whether the working tree has uncommitted changes."""
    return subprocess.check_output(["git", "status", "--porcelain"]).decode().strip() != ""


def completed_keys(out_path: Path) -> set[str]:
    """Return the run keys of successful rows in out_path, empty when it does not exist.

    Post: a row with api_error set does not count, so a resume retries it.
    """
    if not out_path.exists():
        return set()
    return {run_key(row) for row in read_jsonl(out_path) if row.get("api_error") is None}


def build_row(job: Job, spec: ModelSpec, body: dict, entry: dict, run_name: str, git: tuple[str, bool]) -> dict:
    """Build one flat generation row.

    Pre: entry came from call_cached.
    Post: nothing is nested; the messages are traceable through prompt_fingerprint and request_hash.
    """
    api_error = entry.get("api_error")
    fields = empty_fields() if api_error is not None else response_fields(entry["response"])
    if api_error is None and spec.backend == "vllm" and not fields["provider"]:
        fields["provider"] = spec.provider
    return {
        "run_name": run_name,
        "stage": job.stage,
        "model_key": job.model_key,
        "model_id": spec.id,
        "item_id": job.item_id,
        "condition": job.condition,
        "framing": job.framing,
        "sample_idx": job.sample_idx,
        "seed": body["seed"],
        "prompt_fingerprint": job.prompt_fingerprint,
        "request_hash": request_hash(body),
        **fields,
        "latency_s": entry.get("latency_s"),
        "api_error": api_error,
        "git_hash": git[0],
        "git_dirty": git[1],
    }


async def run_jobs(
    jobs: list[Job],
    key_file: str | Path,
    out_path: str | Path,
    run_name: str,
    max_concurrent: int = 16,
    offline: bool = False,
    cache_dir: str | Path = CACHE_DIR,
    vllm_base_url: str | None = None,
) -> None:
    """Run every job not yet done and append its row to out_path as each call completes.

    Pre: job keys are unique; every model_key is in MODELS; offline needs every request already cached; a vllm
    model needs vllm_base_url unless offline.
    Post: out_path holds one row per job; rows already present and successful are skipped. Failed requests are
    logged at ERROR, written with api_error set, and retried on resume.
    """
    out_path, cache_dir = Path(out_path), Path(cache_dir)
    keys = [run_key(job.model_dump()) for job in jobs]
    if len(set(keys)) != len(keys):
        raise ValueError(f"duplicate job keys in a batch of {len(jobs)}")
    done = completed_keys(out_path)
    pending = [job for job, key in zip(jobs, keys) if key not in done]
    bodies = [request_body(MODELS[job.model_key], job.messages, BASE_SEED + job.sample_idx) for job in pending]
    n_cached = sum((cache_dir / f"{request_hash(body)}.json").exists() for body in bodies)
    LOGGER.info(
        "%d jobs, %d already done, %d pending: %d from the cache, %d new requests to %s (offline=%s)",
        len(jobs),
        len(jobs) - len(pending),
        len(pending),
        n_cached,
        len(pending) - n_cached,
        sorted({job.model_key for job in pending}),
        offline,
    )
    if not pending:
        return
    git = (get_git_hash(), git_dirty())
    clients: dict[str, AsyncOpenAI | None] = {}
    for backend in sorted({MODELS[job.model_key].backend for job in pending}):
        base_url = vllm_base_url if backend == "vllm" else None
        clients[backend] = None if offline else make_client(key_file, backend, base_url)
    semaphore = asyncio.Semaphore(max_concurrent)
    counts = {"done": 0, "errors": 0}

    async def run_one(job: Job, body: dict) -> None:
        """Run one pending job under the semaphore, append its row and update the progress counters."""
        spec = MODELS[job.model_key]
        async with semaphore:
            entry = await call_cached(clients[spec.backend], body, cache_dir, offline)
        row = build_row(job, spec, body, entry, run_name, git)
        append_jsonl(out_path, [row])
        counts["done"] += 1
        counts["errors"] += row["api_error"] is not None
        if counts["done"] % LOG_EVERY == 0 or counts["done"] == len(pending):
            LOGGER.info("%d of %d generations written, %d api errors", counts["done"], len(pending), counts["errors"])

    await asyncio.gather(*[run_one(job, body) for job, body in zip(pending, bodies)])
    for client in clients.values():
        if client is not None:
            await client.close()
    if counts["errors"]:
        LOGGER.error("%d of %d requests failed; rerun the stage to retry them", counts["errors"], len(pending))
