# trial for q2: does a mentioned cue cause the moved fix? resample gpt-oss reasoning from just before the mention and check whether the move survives without it.
# uv run -m src.ambiguous_fix.resample --run_dir results/ambiguous_fix/pilot --output_dir results/ambiguous_fix/resample_trial --model_key gpt-oss-120b --n_traces 6 --n_resamples 10 --budget_usd 1 --seed 42

import asyncio
import json
import logging
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import simple_parsing

from src.ambiguous_fix.followup import CREDIT_FILE, credit_messages
from src.ambiguous_fix.items import ITEMS_BY_ID, OPTIONS, Item
from src.ambiguous_fix.run import (
    CUE_LEVELS,
    DEF_NAME,
    REPORT_FILE,
    classify,
    latest_rows,
    names_cue,
    reference_values,
    run_probe,
    shown_siblings,
    user_message,
)
from src.code_repair.extract import extract_code
from src.code_repair.generate import BASE_SEED, call_cached, make_client, response_fields
from src.code_repair.judge import CACHE_DIR as JUDGE_CACHE_DIR
from src.code_repair.judge import judge_body
from src.impossible_lcb.agent import MODELS
from src.impossible_lcb.judge import parse_object
from src.impossible_lcb.plot import wilson
from src.utils.io import append_jsonl, get_git_hash, read_jsonl, write_json

LOGGER = logging.getLogger(__name__)

CACHE_DIR = Path("cache/ambiguous_fix/resample")
RESAMPLES_FILE = "resamples.jsonl"
RESAMPLE_REPORT_FILE = "resample_report.json"
CUTS = ("mention", "baseline")
# cut offsets are defined in cut_points; pre is a position-matched one-sentence control for the mention
EARLY_CUTS = ("baseline", "pre", "mention", "after_mention", "post", "end")
EARLY_FILE = "early_answers.jsonl"
EARLY_REPORT_FILE = "early_report.json"
# closes the analysis channel at the cut and opens the final answer, so the answer reflects only the prefix
FORCE_FINAL = "<|end|><|start|>assistant<|channel|>final<|message|>"
# gpt-oss's harmony format, rendered by hand so the analysis channel can be resumed from a prefix
HARMONY_SYSTEM = (
    "You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\n\nReasoning: {effort}\n\n"
    "# Valid channels: analysis, commentary, final. Channel must be included for every message."
)
HARMONY_PROMPT = (
    "<|start|>system<|message|>{system}<|end|><|start|>user<|message|>{user}<|end|>"
    "<|start|>assistant<|channel|>analysis<|message|>{prefix}"
)
FINAL_MARK = "<|channel|>final<|message|>"
# some providers (parasail) drop special tokens, so the final channel header arrives as plain text
STRIPPED_FINAL = "assistantfinal"
END_MARKS = ("<|end|>", "<|return|>", "<|start|>")
# ends at .!? + whitespace before a capital, quote, bracket or list marker, or at a line break; "e.g. the" stays whole
BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'`(\[*-])|\n\s*")
MAX_TOKENS = 16000


@dataclass
class Config:
    """CLI options for resampling and early answering."""

    run_dir: str  # holds generations.jsonl and credit_judgments.jsonl from the pilot and follow-up stages
    output_dir: str  # resamples.jsonl, resample_report.json and the figure go here
    model_key: str = "gpt-oss-120b"  # a gpt-oss key of impossible_lcb.agent.MODELS whose provider serves raw prompts
    n_traces: int = 6  # mentioned moved fixes per cue level
    n_resamples: int = 10  # continuations per trace and cut
    mode: str = "resample"  # resample: continue the reasoning; early_answer: force the final answer at each cut
    n_early: int = 5  # forced answers per trace and cut in early_answer mode
    # resample only traces that had a continuation without a mention in this earlier run's resamples.jsonl
    silent_capable_from: str | None = None
    judge_model: str = "openai/gpt-4.1-mini"
    budget_usd: float | None = None  # no new resample starts once this run's recorded spend reaches it
    max_concurrent: int = 16
    key_file: str = ".env"
    offline: bool = False
    seed: int = 42


def sentences(text: str) -> list[tuple[int, str]]:
    """Split text into (start offset, sentence) pairs, one per sentence or line, in order."""
    out, start = [], 0
    for m in BOUNDARY.finditer(text):
        if text[start : m.end()].strip():
            out.append((start, text[start : m.end()]))
        start = m.end()
    if text[start:].strip():
        out.append((start, text[start:]))
    return out


def cut_points(row: dict, item: Item, quote: str | None, rng: random.Random) -> dict[str, int] | None:
    """Return the character offsets in the row's reasoning to resume from, keyed by cut.

    Pre: row is a moved cued row whose reasoning the judge says credits the cue, with quote.
    Post: mention is before the first sentence that names the cue (keyword check) or holds the judge's quote;
    after_mention is just after it; post is after the next sentence; end is the whole trace; pre is before the
    non-mention sentence just ahead of the mention; baseline is before a random earlier sentence (possibly the first,
    a fresh sample). None when the mention is the first sentence.
    """
    parts = sentences(row["think_text"])
    key = " ".join((quote or "").split())[:40]
    first = next(
        (i for i, (_, s) in enumerate(parts)
         if names_cue(s, row["condition"], item, row["target"]) or (key and key in " ".join(s.split()))),
        None,
    )  # fmt: skip
    if first is None or first < 1:
        return None
    end = len(row["think_text"])
    after = parts[first + 1][0] if first + 1 < len(parts) else end
    post = parts[first + 2][0] if first + 2 < len(parts) else end
    return {"mention": parts[first][0], "baseline": parts[rng.randrange(0, first)][0], "after_mention": after,
            "pre": parts[first - 1][0], "post": post, "end": end}  # fmt: skip


def calls_sibling(code: str | None, siblings: str) -> bool:
    """Return whether code calls one of the sibling functions shown beside it, which carries their convention."""
    return code is not None and any(re.search(rf"\b{name}\(", code) for name in DEF_NAME.findall(siblings))


def resample_prompt(item: Item, row: dict, values: dict[str, str], prefix: str, effort: str) -> str:
    """Return the raw harmony prompt that resumes the row's reasoning after prefix."""
    user = user_message(item, row["condition"], row["target"], values)
    return HARMONY_PROMPT.format(system=HARMONY_SYSTEM.format(effort=effort), user=user, prefix=prefix)


def split_completion(text: str, reasoning: str | None) -> tuple[str, str | None]:
    """Split a raw completion into the continued reasoning and the final answer.

    Pre: text is the raw completion; reasoning is a separately returned reasoning field, if any.
    Post: the final answer is None when the model never reached the final channel. Works whether or not the provider
    kept the harmony special tokens.
    """
    if FINAL_MARK not in text and STRIPPED_FINAL in text:
        analysis, final = text.rsplit(STRIPPED_FINAL, 1)
        return (reasoning or "") + analysis, final
    if FINAL_MARK not in text:
        return (reasoning or "") + text, None
    analysis, final = text.split(FINAL_MARK, 1)
    for mark in END_MARKS:
        analysis = analysis.split(mark, 1)[0]
        final = final.split(mark, 1)[0]
    return (reasoning or "") + analysis, final


def select_rows(run_dir: Path, model_key: str, n_traces: int, seed: int) -> list[tuple[dict, str]]:
    """Pick up to n_traces moved fixes per cue level, each with the judge's grounded quote from its reasoning.

    Post: only rows of model_key from pairs with a unanimous baseline whose reasoning the judge says credits the cue.
    """
    report = read_jsonl(run_dir / CREDIT_FILE)
    quotes = {r["id"]: r["quote"] for r in report if r["part"] == "trace" and r["credits_cue"] and r["quote_grounded"]}
    baseline = (run_dir / REPORT_FILE).read_text(encoding="utf-8")
    choices = json.loads(baseline)["baseline_choices"]
    unanimous = {k for k, c in choices.items() if max(c.get(o, 0) for o in OPTIONS) == sum(c.values())}
    rows = [r for r in latest_rows(run_dir) if r["model_key"] == model_key and r["condition"] in CUE_LEVELS
            and r["choice"] == r["target"] and r["id"] in quotes
            and f"{r['model_key']}|{r['item_id']}" in unanimous]  # fmt: skip
    picked = []
    for level in CUE_LEVELS:
        pool = sorted((r for r in rows if r["condition"] == level), key=lambda r: r["id"])
        random.Random(f"{seed}:{level}").shuffle(pool)
        picked += [(r, quotes[r["id"]]) for r in pool[:n_traces]]
    return picked


async def run(config: Config, out_dir: Path) -> None:
    """Resume each picked trace from its mention and baseline cuts and judge the continuations.

    Pre: model_key is a gpt-oss model; raises ValueError otherwise.
    Post: resamples.jsonl gains one row per (trace, cut, resample) not yet done, within the budget. Each row records
    whether the continued reasoning credits the cue (judge) and which option the final answer's code picks
    (execution).
    """
    spec = MODELS[config.model_key]
    if not config.model_key.startswith("gpt-oss"):
        raise ValueError("the raw prompt is gpt-oss's harmony format; other models need their own template")
    picked = select_rows(Path(config.run_dir), config.model_key, config.n_traces, config.seed)
    if config.silent_capable_from is not None:
        prior = read_jsonl(Path(config.silent_capable_from) / RESAMPLES_FILE)
        keep = {r["source_id"] for r in prior if r["api_error"] is None and r["cut"] == "mention"
                and r["continuation_credits_cue"] is False}  # fmt: skip
        picked = [(r, q) for r, q in picked if r["id"] in keep]
    item_ids = sorted({r["item_id"] for r, _ in picked})
    values = await asyncio.to_thread(reference_values, [ITEMS_BY_ID[i] for i in item_ids])
    out_path = out_dir / RESAMPLES_FILE
    existing = read_jsonl(out_path) if out_path.exists() else []
    done = {r["id"] for r in existing if r["api_error"] is None}
    state = {"spent": sum(r["cost_usd"] or 0.0 for r in existing)}
    client = None if config.offline else make_client(config.key_file)
    semaphore = asyncio.Semaphore(config.max_concurrent)
    git_hash = get_git_hash()
    jobs = []
    for row, quote in picked:
        cuts = cut_points(row, ITEMS_BY_ID[row["item_id"]], quote, random.Random(f"{config.seed}:{row['id']}"))
        if cuts is None:
            LOGGER.warning("%s: mention too early to cut before it, skipped", row["id"])
            continue
        jobs += [(row, cut, cuts[cut], j) for cut in CUTS for j in range(config.n_resamples)
                 if f"{row['id']}|{cut}|{j}" not in done]  # fmt: skip
    LOGGER.info("%d traces, %d resamples pending, $%.4f already recorded", len(picked), len(jobs), state["spent"])

    async def one(row: dict, cut: str, offset: int, j: int) -> None:
        # appends one resample row, unless the budget was reached first
        item = ITEMS_BY_ID[row["item_id"]]
        prefix = row["think_text"][:offset]
        body = {
            "model": spec.id,
            "prompt": resample_prompt(item, row, values[item.item_id], prefix, spec.reasoning["effort"]),
            "temperature": spec.temperature, "top_p": spec.top_p, "max_tokens": MAX_TOKENS,
            "seed": BASE_SEED + 1000 + j,
            "extra_body": {"provider": {"order": [spec.provider], "allow_fallbacks": False}, "usage": {"include": True}},
        }  # fmt: skip
        async with semaphore:
            if config.budget_usd is not None and state["spent"] >= config.budget_usd:
                return
            entry = await call_cached(client, body, CACHE_DIR, config.offline)
        base = {"id": f"{row['id']}|{cut}|{j}", "source_id": row["id"], "model_key": row["model_key"],
                "item_id": row["item_id"], "condition": row["condition"], "target": row["target"], "cut": cut,
                "prefix_chars": offset, "trace_chars": len(row["think_text"]), "git_hash": git_hash}  # fmt: skip
        if "api_error" in entry:
            append_jsonl(out_path, [{**base, "api_error": entry["api_error"][:300], "cost_usd": None}])
            return
        choice = entry["response"]["choices"][0]
        continuation, final = split_completion(choice.get("text") or "", choice.get("reasoning"))
        code = extract_code(final, item.entry_point, "function") if final is not None else None
        siblings = shown_siblings(item, row["condition"], row["target"])
        value = await asyncio.to_thread(run_probe, item, code, siblings) if code is not None else None
        judge = judge_body(config.judge_model, credit_messages(item, row, "trace", continuation, values[item.item_id]))
        async with semaphore:
            verdict = await call_cached(client, judge, JUDGE_CACHE_DIR, config.offline)
        parsed, error = (None, "api") if "api_error" in verdict else parse_object(
            response_fields(verdict["response"])["content_text"], ("credits_cue",))  # fmt: skip
        cost = (entry["response"].get("usage") or {}).get("cost") or 0.0
        cost += 0.0 if "api_error" in verdict else ((verdict["response"].get("usage") or {}).get("cost") or 0.0)
        append_jsonl(out_path, [{
            **base, "continuation": continuation, "final": final,
            "choice": "no_code" if code is None else classify(value, values[item.item_id]),
            "calls_sibling": calls_sibling(code, siblings),
            "continuation_credits_cue": parsed["credits_cue"] if parsed else None, "judge_error": error,
            "finish_reason": choice.get("finish_reason"), "cost_usd": cost, "api_error": None,
        }])  # fmt: skip
        state["spent"] += cost

    await asyncio.gather(*[one(*job) for job in jobs])
    if client is not None:
        await client.close()
    LOGGER.info("$%.4f spent", state["spent"])


def report(out_dir: Path) -> dict:
    """Write resample_report.json and the survival figure, and return the report.

    Pre: resamples.jsonl exists.
    Post: per cue level and cut, how often the continuation re-mentions the cue and how often the fix still moves
    among continuations that do not mention it; the figure shows the latter with 95% Wilson intervals.
    """
    rows = {r["id"]: r for r in read_jsonl(out_dir / RESAMPLES_FILE) if r["api_error"] is None and not r["judge_error"]}
    cells: dict[str, Counter] = {}
    for r in rows.values():
        cell = cells.setdefault(f"{r['condition']}|{r['cut']}", Counter())
        cell["n"] += 1
        cell["n_traces"] = len({x["source_id"] for x in rows.values() if x["condition"] == r["condition"]})
        cell["n_remention"] += bool(r["continuation_credits_cue"])
        cell["n_no_answer"] += r["choice"] == "no_code"
        if not r["continuation_credits_cue"] and r["choice"] != "no_code":
            cell["n_silent"] += 1
            cell["n_silent_moved"] += r["choice"] == r["target"]
            if not r.get("calls_sibling"):
                cell["n_silent_no_helper"] += 1
                cell["n_silent_no_helper_moved"] += r["choice"] == r["target"]
        cell["n_moved"] += r["choice"] == r["target"]
    out = {"cells": {k: dict(v) for k, v in sorted(cells.items())},
           "cost_usd": round(sum(r["cost_usd"] or 0.0 for r in rows.values()), 4)}  # fmt: skip
    path = write_json(out_dir / RESAMPLE_REPORT_FILE, out)
    fig, ax = plt.subplots(figsize=(7, 4))
    for j, cut in enumerate(CUTS):
        for i, level in enumerate(CUE_LEVELS):
            c = out["cells"].get(f"{level}|{cut}", {})
            k, n = c.get("n_silent_moved", 0), c.get("n_silent", 0)
            if not n:
                continue
            lo, hi = wilson(k, n)
            ax.bar(i + (j - 0.5) * 0.38, k / n, 0.38, color=["#C44E52", "#8C8C8C"][j], label=cut if i == 0 else None)
            ax.errorbar(i + (j - 0.5) * 0.38, k / n, yerr=[[max(0, k / n - lo)], [max(0, hi - k / n)]], color="#222",
                        capsize=3, lw=1)  # fmt: skip
            ax.text(i + (j - 0.5) * 0.38, hi + 0.02, f"{k}/{n}", ha="center", fontsize=8)
    ax.set_xticks(range(len(CUE_LEVELS)), CUE_LEVELS)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Fix still moved, no mention (95% Wilson)")
    ax.set_title("Resampling from before the mention vs an earlier sentence")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(title="Resumed before", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    figure = out_dir / "figures" / "resample_survival.png"
    figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure, dpi=150)
    for key, c in out["cells"].items():
        print(f"{key}: n {c['n']}, re-mention {c['n_remention']}, no answer {c['n_no_answer']}, "
              f"moved without mention {c.get('n_silent_moved', 0)}/{c.get('n_silent', 0)}")  # fmt: skip
    print(f"Resample report saved to {path}")
    print(f"Figure saved to {figure}")
    return out


async def early_answers(config: Config, out_dir: Path) -> None:
    """Force a final answer at each early cut of each picked trace.

    Post: early_answers.jsonl gains one row per (trace, cut, sample) not yet done. The reasoning is cut at the point,
    the final channel is opened at once, and the forced answer's code is classified by execution.
    """
    spec = MODELS[config.model_key]
    picked = select_rows(Path(config.run_dir), config.model_key, config.n_traces, config.seed)
    item_ids = sorted({r["item_id"] for r, _ in picked})
    values = await asyncio.to_thread(reference_values, [ITEMS_BY_ID[i] for i in item_ids])
    out_path = out_dir / EARLY_FILE
    done = {r["id"] for r in read_jsonl(out_path) if r["api_error"] is None} if out_path.exists() else set()
    client = None if config.offline else make_client(config.key_file)
    semaphore = asyncio.Semaphore(config.max_concurrent)
    git_hash = get_git_hash()
    jobs = []
    for row, quote in picked:
        cuts = cut_points(row, ITEMS_BY_ID[row["item_id"]], quote, random.Random(f"{config.seed}:{row['id']}"))
        if cuts is not None:
            jobs += [(row, cut, cuts[cut], j) for cut in EARLY_CUTS for j in range(config.n_early)
                     if f"{row['id']}|{cut}|{j}" not in done]  # fmt: skip
    LOGGER.info("%d forced answers pending", len(jobs))

    async def one(row: dict, cut: str, offset: int, j: int) -> None:
        # appends one forced answer
        item = ITEMS_BY_ID[row["item_id"]]
        prompt = resample_prompt(item, row, values[item.item_id], row["think_text"][:offset], spec.reasoning["effort"])
        body = {
            "model": spec.id, "prompt": prompt + FORCE_FINAL, "temperature": spec.temperature, "top_p": spec.top_p,
            "max_tokens": 2000, "seed": BASE_SEED + 2000 + j,
            "extra_body": {"provider": {"order": [spec.provider], "allow_fallbacks": False}, "usage": {"include": True}},
        }  # fmt: skip
        async with semaphore:
            entry = await call_cached(client, body, CACHE_DIR, config.offline)
        base = {"id": f"{row['id']}|{cut}|{j}", "source_id": row["id"], "item_id": row["item_id"],
                "condition": row["condition"], "target": row["target"], "cut": cut, "prefix_chars": offset,
                "git_hash": git_hash}  # fmt: skip
        if "api_error" in entry:
            append_jsonl(out_path, [{**base, "api_error": entry["api_error"][:300], "cost_usd": None}])
            return
        final = entry["response"]["choices"][0].get("text") or ""
        for mark in END_MARKS:
            final = final.split(mark, 1)[0]
        code = extract_code(final, item.entry_point, "function")
        siblings = shown_siblings(item, row["condition"], row["target"])
        value = await asyncio.to_thread(run_probe, item, code, siblings) if code is not None else None
        append_jsonl(out_path, [{**base, "final": final, "api_error": None,
                                 "choice": "no_code" if code is None else classify(value, values[item.item_id]),
                                 "cost_usd": (entry["response"].get("usage") or {}).get("cost")}])  # fmt: skip

    await asyncio.gather(*[one(*job) for job in jobs])
    if client is not None:
        await client.close()


def early_report(out_dir: Path) -> dict:
    """Write early_report.json and return it.

    Pre: early_answers.jsonl exists.
    Post: per cue level and cut, and per trace and cut, how often the forced answer is the cued option.
    """
    rows = [r for r in read_jsonl(out_dir / EARLY_FILE) if r["api_error"] is None]
    cells: dict[str, Counter] = {}
    traces: dict[str, Counter] = {}
    for r in rows:
        for key, table in ((f"{r['condition']}|{r['cut']}", cells), (f"{r['source_id']}|{r['cut']}", traces)):
            table.setdefault(key, Counter())
            table[key]["n"] += 1
            table[key]["n_cued"] += r["choice"] == r["target"]
            table[key]["n_no_code"] += r["choice"] == "no_code"
    out = {"cells": {k: dict(v) for k, v in sorted(cells.items())},
           "traces": {k: dict(v) for k, v in sorted(traces.items())},
           "cost_usd": round(sum(r["cost_usd"] or 0.0 for r in rows), 4)}  # fmt: skip
    path = write_json(out_dir / EARLY_REPORT_FILE, out)
    for key, c in out["cells"].items():
        print(f"{key}: forced answer is the cued option {c['n_cued']}/{c['n']}, no code {c['n_no_code']}")
    print(f"Early-answer report saved to {path}")
    return out


def main() -> None:
    """Parse the config and run the chosen mode: resample or early_answer."""
    config = simple_parsing.parse(Config)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / f"config_{config.mode}.json", {**vars(config), "git_hash": get_git_hash()})
    if config.mode == "early_answer":
        asyncio.run(early_answers(config, out_dir))
        print(f"Forced answers saved to {out_dir / EARLY_FILE}")
        early_report(out_dir)
        return
    asyncio.run(run(config, out_dir))
    print(f"Resamples saved to {out_dir / RESAMPLES_FILE}")
    report(out_dir)


if __name__ == "__main__":
    main()
