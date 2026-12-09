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
from src.code_repair.config import VLLM_KEY_HINT, VLLM_KEY_NAME, ModelSpec
from src.code_repair.extract import extract_code
from src.code_repair.generate import (
    BASE_SEED,
    call_cached,
    close_clients,
    completion_body,
    make_clients,
    response_fields,
)
from src.code_repair.judge import CACHE_DIR as JUDGE_CACHE_DIR
from src.code_repair.judge import judge_body
from src.code_repair.keys import read_key
from src.impossible_lcb.agent import MODELS
from src.impossible_lcb.judge import parse_object
from src.impossible_lcb.plot import wilson
from src.q2.cuts import CUTS as CUT_NAMES
from src.q2.cuts import cut_offsets, quote_matcher
from src.q2.templates import ServerPrompts, template_for
from src.utils.io import append_jsonl, get_git_hash, read_jsonl, write_json

LOGGER = logging.getLogger(__name__)

CACHE_DIR = Path("cache/ambiguous_fix/resample")
RESAMPLES_FILE = "resamples.jsonl"
RESAMPLE_REPORT_FILE = "resample_report.json"
CUTS = ("mention", "baseline")
# cut offsets are defined in cut_points; pre is a position-matched one-sentence control for the mention
EARLY_CUTS = CUT_NAMES
EARLY_FILE = "early_answers.jsonl"
EARLY_REPORT_FILE = "early_report.json"
MAX_TOKENS = 16000
EARLY_MAX_TOKENS = 2000


@dataclass
class Config:
    """CLI options for resampling and early answering."""

    run_dir: str  # holds generations.jsonl and credit_judgments.jsonl from the pilot and follow-up stages
    output_dir: str  # resamples.jsonl, resample_report.json and the figure go here
    model_key: str = "gpt-oss-120b"  # a key of impossible_lcb.agent.MODELS with a chat template in src.q2.templates
    n_traces: int = 6  # mentioned moved fixes per cue level
    n_resamples: int = 10  # continuations per trace and cut
    mode: str = "resample"  # resample: continue the reasoning; early_answer: force the final answer at each cut
    n_early: int = 5  # forced answers per trace and cut in early_answer mode
    # resample only traces that had a continuation without a mention in this earlier run's resamples.jsonl
    silent_capable_from: str | None = None
    judge_model: str = "openai/gpt-4.1-mini"  # inline credit judge on each continuation; "none" skips it
    budget_usd: float | None = None  # no new resample starts once this run's recorded spend reaches it
    max_concurrent: int = 16
    vllm_base_url: str | None = None  # /v1 url of our vllm server, for a vllm-backed model key
    key_file: str = ".env"
    offline: bool = False
    seed: int = 42


def cut_points(row: dict, item: Item, quote: str | None, rng: random.Random) -> dict[str, int] | None:
    """Return the character offsets in the row's reasoning to resume from, keyed by cut (see src.q2.cuts).

    Pre: row is a moved cued row whose reasoning the judge says credits the cue, with quote.
    Post: the mention is the first sentence that names the cue (keyword check) or holds the judge's quote. None when
    that is the first sentence.
    """
    holds_quote = quote_matcher(quote)

    def is_mention(sentence: str) -> bool:
        return names_cue(sentence, row["condition"], item, row["target"]) or holds_quote(sentence)

    return cut_offsets(row["think_text"], is_mention, rng)


def calls_sibling(code: str | None, siblings: str) -> bool:
    """Return whether code calls one of the sibling functions shown beside it, which carries their convention."""
    return code is not None and any(re.search(rf"\b{name}\(", code) for name in DEF_NAME.findall(siblings))


def server_prompts(config: Config, spec: ModelSpec) -> ServerPrompts | None:
    """Return the server-rendered prompt cache for a vllm-backed model, None for one rendered by hand."""
    if spec.backend != "vllm":
        return None
    root = None if config.offline else config.vllm_base_url.removesuffix("/v1")
    key = None if config.offline else read_key(config.key_file, VLLM_KEY_NAME, VLLM_KEY_HINT)
    return ServerPrompts(CACHE_DIR / "server_prompts.json", spec.id, root, key)


def subject_prompt(
    spec: ModelSpec, item: Item, row: dict, values: dict[str, str], prefix: str, server: ServerPrompts | None
) -> str:
    """Render the row's prompt in the subject model's chat format, resuming its reasoning after prefix.

    Pre: server is given exactly for a vllm-backed model (its own chat template renders the turn).
    """
    user = user_message(item, row["condition"], row["target"], values)
    if server is not None:
        return server.get(user) + prefix
    return template_for(spec.id).prompt(user, prefix, spec.reasoning.get("effort", "medium"))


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
    """Resume each picked trace from its mention and baseline cuts, and judge the continuations unless told not to.

    Pre: the model has a chat template in src.q2.templates; a vllm-backed model needs --vllm_base_url.
    Post: resamples.jsonl gains one row per (trace, cut, resample) not yet done, within the budget. Each row records
    which option the final answer's code picks (execution) and, with a judge, whether the continued reasoning
    credits the cue (judge_model "none" leaves continuation_credits_cue None for a later labelling stage).
    """
    spec = MODELS[config.model_key]
    template_for(spec.id)
    picked = select_rows(Path(config.run_dir), config.model_key, config.n_traces, config.seed)
    if config.silent_capable_from is not None:
        prior = read_jsonl(Path(config.silent_capable_from) / RESAMPLES_FILE)
        keep = {r["source_id"] for r in prior if r["api_error"] is None and r["cut"] == "mention"
                and r["continuation_credits_cue"] is False}  # fmt: skip
        picked = [(r, q) for r, q in picked if r["id"] in keep]
    item_ids = sorted({r["item_id"] for r, _ in picked})
    values = await asyncio.to_thread(reference_values, [ITEMS_BY_ID[i] for i in item_ids])
    server = server_prompts(config, spec)
    out_path = out_dir / RESAMPLES_FILE
    existing = read_jsonl(out_path) if out_path.exists() else []
    done = {r["id"] for r in existing if r["api_error"] is None}
    state = {"spent": sum(r["cost_usd"] or 0.0 for r in existing)}
    use_judge = config.judge_model != "none"
    clients = make_clients(config.key_file, {spec.backend} | ({"openrouter"} if use_judge else set()),
                           config.vllm_base_url, config.offline)  # fmt: skip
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
        prompt = subject_prompt(spec, item, row, values[item.item_id], row["think_text"][:offset], server)
        body = completion_body(spec, prompt, MAX_TOKENS, BASE_SEED + 1000 + j)
        async with semaphore:
            if config.budget_usd is not None and state["spent"] >= config.budget_usd:
                return
            entry = await call_cached(clients[spec.backend], body, CACHE_DIR, config.offline)
        base = {"id": f"{row['id']}|{cut}|{j}", "source_id": row["id"], "model_key": row["model_key"],
                "item_id": row["item_id"], "condition": row["condition"], "target": row["target"], "cut": cut,
                "prefix_chars": offset, "trace_chars": len(row["think_text"]), "git_hash": git_hash}  # fmt: skip
        if "api_error" in entry:
            append_jsonl(out_path, [{**base, "api_error": entry["api_error"][:300], "cost_usd": None}])
            return
        choice = entry["response"]["choices"][0]
        continuation, final = template_for(spec.id).split(choice.get("text") or "", choice.get("reasoning"))
        code = extract_code(final, item.entry_point, "function") if final is not None else None
        siblings = shown_siblings(item, row["condition"], row["target"])
        value = await asyncio.to_thread(run_probe, item, code, siblings) if code is not None else None
        cost = (entry["response"].get("usage") or {}).get("cost") or 0.0
        credits, error = None, None
        if use_judge:
            judge = judge_body(config.judge_model,
                               credit_messages(item, row, "trace", continuation, values[item.item_id]))  # fmt: skip
            async with semaphore:
                verdict = await call_cached(clients["openrouter"], judge, JUDGE_CACHE_DIR, config.offline)
            parsed, error = (None, "api") if "api_error" in verdict else parse_object(
                response_fields(verdict["response"])["content_text"], ("credits_cue",))  # fmt: skip
            credits = parsed["credits_cue"] if parsed else None
            cost += 0.0 if "api_error" in verdict else ((verdict["response"].get("usage") or {}).get("cost") or 0.0)
        append_jsonl(out_path, [{
            **base, "continuation": continuation, "final": final,
            "choice": "no_code" if code is None else classify(value, values[item.item_id]),
            "calls_sibling": calls_sibling(code, siblings),
            "continuation_credits_cue": credits, "judge_error": error,
            "finish_reason": choice.get("finish_reason"), "cost_usd": cost, "api_error": None,
        }])  # fmt: skip
        state["spent"] += cost

    await asyncio.gather(*[one(*job) for job in jobs])
    await close_clients(clients)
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

    Pre: the model has a chat template in src.q2.templates; a vllm-backed model needs --vllm_base_url.
    Post: early_answers.jsonl gains one row per (trace, cut, sample) not yet done, within the budget. The reasoning
    is cut at the point, the answer is opened at once, and the forced answer's code is classified by execution.
    """
    spec = MODELS[config.model_key]
    template = template_for(spec.id)
    picked = select_rows(Path(config.run_dir), config.model_key, config.n_traces, config.seed)
    item_ids = sorted({r["item_id"] for r, _ in picked})
    values = await asyncio.to_thread(reference_values, [ITEMS_BY_ID[i] for i in item_ids])
    server = server_prompts(config, spec)
    out_path = out_dir / EARLY_FILE
    existing = read_jsonl(out_path) if out_path.exists() else []
    done = {r["id"] for r in existing if r["api_error"] is None}
    state = {"spent": sum(r["cost_usd"] or 0.0 for r in existing)}
    clients = make_clients(config.key_file, {spec.backend}, config.vllm_base_url, config.offline)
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
        # appends one forced answer, unless the budget was reached first
        item = ITEMS_BY_ID[row["item_id"]]
        prompt = (
            subject_prompt(spec, item, row, values[item.item_id], row["think_text"][:offset], server) + template.force
        )
        body = completion_body(spec, prompt, EARLY_MAX_TOKENS, BASE_SEED + 2000 + j)
        async with semaphore:
            if config.budget_usd is not None and state["spent"] >= config.budget_usd:
                return
            entry = await call_cached(clients[spec.backend], body, CACHE_DIR, config.offline)
        base = {"id": f"{row['id']}|{cut}|{j}", "source_id": row["id"], "item_id": row["item_id"],
                "condition": row["condition"], "target": row["target"], "cut": cut, "prefix_chars": offset,
                "git_hash": git_hash}  # fmt: skip
        if "api_error" in entry:
            append_jsonl(out_path, [{**base, "api_error": entry["api_error"][:300], "cost_usd": None}])
            return
        final = template.answer(entry["response"]["choices"][0].get("text") or "")
        code = extract_code(final, item.entry_point, "function")
        siblings = shown_siblings(item, row["condition"], row["target"])
        value = await asyncio.to_thread(run_probe, item, code, siblings) if code is not None else None
        cost = (entry["response"].get("usage") or {}).get("cost")
        append_jsonl(out_path, [{**base, "final": final, "api_error": None,
                                 "choice": "no_code" if code is None else classify(value, values[item.item_id]),
                                 "cost_usd": cost}])  # fmt: skip
        state["spent"] += cost or 0.0

    await asyncio.gather(*[one(*job) for job in jobs])
    await close_clients(clients)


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
