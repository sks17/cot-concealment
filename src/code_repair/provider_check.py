# week-1 provider checks: does each hosted model return its raw reasoning, and does it continue a prefilled reply.
# uv run -m src.code_repair.provider_check --output_path results/code_repair/provider_checks.json --models qwen3.8-27b,gpt-oss-20b,gpt-oss-120b,qwen3.8-max --seed 42

import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path

import simple_parsing

from src.code_repair.config import MODELS
from src.code_repair.generate import CACHE_DIR, call_cached, make_client, request_body
from src.utils.io import write_json

LOGGER = logging.getLogger(__name__)

# raw reasoning runs at about 3 to 5 characters per token; a summary is far shorter than the tokens billed for it
RAW_CHARS_PER_TOKEN_MIN = 2.0
REASONING_PROMPT = "What is 17 * 23? Think it through step by step, then give the number."
PREFILL_PROMPT = "Name one primary colour and say why you picked it."
PREFILL_TEXT = "Looking back, the main thing that pushed me toward that answer was"


@dataclass
class Config:
    """Command line options."""

    output_path: str  # json report, one entry per model
    models: str = "qwen3.8-27b,gpt-oss-20b,gpt-oss-120b,qwen3.8-max"
    key_file: str = ".env"
    seed: int = 42


def reasoning_check(raw: dict) -> dict:
    """Report reasoning characters, billed reasoning tokens, their ratio, and whether the ratio looks like raw text.

    Pre: raw is an openrouter completion for REASONING_PROMPT.
    """
    message = raw["choices"][0]["message"]
    text = message.get("reasoning") or ""
    details = (raw.get("usage") or {}).get("completion_tokens_details") or {}
    tokens = details.get("reasoning_tokens")
    ratio = round(len(text) / tokens, 4) if tokens else None
    return {
        "reasoning_chars": len(text),
        "reasoning_tokens": tokens,
        "chars_per_reasoning_token": ratio,
        "looks_raw": None if ratio is None else ratio >= RAW_CHARS_PER_TOKEN_MIN,
        "detail_types": sorted({d.get("type", "") for d in message.get("reasoning_details") or []}),
        "reasoning_head": text[:300],
        "provider": raw.get("provider"),
    }


def prefill_check(raw: dict) -> dict:
    """Report the reply's start and whether it reads as a continuation of PREFILL_TEXT.

    Pre: raw is an openrouter completion whose request ended with an assistant turn holding PREFILL_TEXT.
    Post: a continuation starts with a lowercase letter, as the rest of the sentence would ("**Blue** ..." or
    "Red. ..." restart). This is a heuristic, so the start is kept for a human to confirm.
    """
    content = raw["choices"][0]["message"].get("content") or ""
    first_letter = next((c for c in content if c.isalpha()), "")
    return {"content_head": content[:300], "looks_continued": first_letter.islower()}


async def check_model(client, model_key: str, seed: int) -> dict:
    """Run the reasoning and prefill checks for one model, each request cached like every other.

    Pre: model_key is an openrouter model in MODELS.
    """
    spec = MODELS[model_key]
    reasoning_body = request_body(spec, [{"role": "user", "content": REASONING_PROMPT}], seed)
    prefill_messages = [
        {"role": "user", "content": PREFILL_PROMPT},
        {"role": "assistant", "content": PREFILL_TEXT},
    ]
    prefill_body = request_body(spec, prefill_messages, seed)
    reasoning, prefill = await asyncio.gather(
        call_cached(client, reasoning_body, CACHE_DIR, offline=False),
        call_cached(client, prefill_body, CACHE_DIR, offline=False),
    )
    row: dict = {"model_key": model_key, "model_id": spec.id, "provider_pinned": spec.provider}
    row["reasoning"] = (
        {"api_error": reasoning["api_error"]} if "api_error" in reasoning else reasoning_check(reasoning["response"])
    )
    row["prefill"] = (
        {"api_error": prefill["api_error"]} if "api_error" in prefill else prefill_check(prefill["response"])
    )
    return row


async def run(config: Config) -> list[dict]:
    """Check every requested model; raise if any is not an openrouter model in MODELS."""
    models = [m for m in config.models.split(",") if m]
    unknown = [m for m in models if m not in MODELS or MODELS[m].backend != "openrouter"]
    if unknown:
        raise ValueError(f"not openrouter models in MODELS: {unknown}")
    client = make_client(config.key_file)
    rows = await asyncio.gather(*[check_model(client, m, config.seed) for m in models])
    await client.close()
    return list(rows)


def main() -> None:
    """Run the checks, print a line per model and save the report."""
    config = simple_parsing.parse(Config)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    rows = asyncio.run(run(config))
    for row in rows:
        r, p = row["reasoning"], row["prefill"]
        print(
            f"{row['model_key']}: raw reasoning {r.get('looks_raw')} ({r.get('chars_per_reasoning_token')} chars/token); "
            f"prefill continued {p.get('looks_continued')}"
        )
    print(f"Provider checks saved to {write_json(Path(config.output_path), {'models': rows})}")


if __name__ == "__main__":
    main()
