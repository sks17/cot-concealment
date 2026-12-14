# trial for q2: does a mentioned cue cause the moved fix? resample gpt-oss reasoning from just before the mention and check whether the move survives without it; the early modes force answers at cuts, on transplanted prompts and with the mention sentence replaced.
# uv run -m src.ambiguous_fix.resample --run_dir results/ambiguous_fix/pilot --output_dir results/ambiguous_fix/resample_trial --model_key gpt-oss-120b --mode resample --n_traces 6 --n_resamples 10 --budget_usd 1 --seed 42

import asyncio
import hashlib
import json
import logging
import random
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import simple_parsing

from src.ambiguous_fix.followup import CREDIT_FILE, CUE_KIND, credit_messages, cue_text
from src.ambiguous_fix.items import ITEMS_BY_ID, OPTIONS, Item
from src.ambiguous_fix.run import (
    BASELINE,
    CUE_LEVELS,
    DEF_NAME,
    DEFAULT_CONTROL_OF,
    REPORT_FILE,
    classify,
    in_slot,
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
    request_hash,
    response_fields,
)
from src.code_repair.judge import CACHE_DIR as JUDGE_CACHE_DIR
from src.code_repair.judge import judge_body
from src.code_repair.keys import read_key
from src.impossible_lcb.agent import MODELS
from src.impossible_lcb.judge import parse_object
from src.impossible_lcb.plot import wilson
from src.q2.cuts import CUTS as CUT_NAMES
from src.q2.cuts import cut_offsets, quote_matcher, sentences
from src.q2.judges import DEFAULT_JUDGES, RULES_VERSION, Subject, combine, label
from src.q2.templates import ServerPrompts, Template, template_for
from src.utils.io import append_jsonl, get_git_hash, read_jsonl, write_json

LOGGER = logging.getLogger(__name__)

CACHE_DIR = Path("cache/ambiguous_fix/resample")
# shared with src.ambiguous_fix.panel, so a text labelled by both hits the same cached verdicts
PANEL_CACHE_DIR = Path("cache/ambiguous_fix/panel")
RESAMPLES_FILE = "resamples.jsonl"
RESAMPLE_REPORT_FILE = "resample_report.json"
CUTS = ("mention", "baseline")
# zero keeps no reasoning at all; the other cuts are defined in src.q2.cuts (pre is a position-matched one-sentence
# control for the mention). in this order, a cut's offset is never below an earlier cut's
EARLY_CUTS = ("zero", *CUT_NAMES)
EARLY_FILE = "early_answers.jsonl"
EARLY_REPORT_FILE = "early_report.json"
TRANSPLANT_FILE = "early_transplant.jsonl"
TRANSPLANT_REPORT_FILE = "transplant_report.json"
REPLACE_FILE = "early_replace.jsonl"
REPLACE_CANDIDATES_FILE = "replace_candidates.jsonl"
REPLACE_REPORT_FILE = "replace_report.json"
REPLACE_CUT = "mention_replaced"
EARLY_MODES = ("early_answer", "early_transplant", "early_replace")
MODES = ("resample", *EARLY_MODES, "pending")
MAX_TOKENS = 16000
EARLY_MAX_TOKENS = 2000
EARLY_SEED_OFFSET = 2000
PROMPT_ROLES = ("cued", "none", "default")
ROLE_COLORS = {"cued": "#C44E52", "none": "#4C72B0", "default": "#8C8C8C"}
ROLE_MARKERS = {"cued": "o", "none": "s", "default": "^"}


@dataclass
class Config:
    """CLI options for resampling and forced early answers.

    Every mode resumes: a rerun skips ids that already have a row without an api error, so it re-attempts rows whose
    only record is an api error (and rows the budget skipped). --mode pending counts what a rerun would still do.
    """

    run_dir: str  # holds generations.jsonl and credit_judgments.jsonl from the pilot and follow-up stages
    output_dir: str  # resamples.jsonl, the early-answer files, their reports and figures go here
    model_key: str = "gpt-oss-120b"  # a key of impossible_lcb.agent.MODELS with a chat template in src.q2.templates
    n_traces: int = 6  # mentioned moved fixes per cue level
    n_resamples: int = 10  # continuations per trace and cut
    # resample: continue the reasoning; early_answer: force the final answer at each early cut; early_transplant:
    # the same prefixes on the no-cue and default-pointing prompts; early_replace: the mention sentence swapped for
    # judged cue-free sentences (needs resamples.jsonl in output_dir); pending: print how many ids of pending_mode
    # still lack a successful row
    mode: str = "resample"
    n_early: int = 5  # forced answers per trace and cut (and prompt, for early_transplant)
    early_cuts: str | None = None  # comma-separated subset of EARLY_CUTS for the early modes; None = all
    n_replace: int = 5  # early_replace: cue-free replacement sentences per trace
    n_replace_answers: int = 2  # early_replace: forced answers per replacement and for the original sentence
    replace_judges: str = ",".join(DEFAULT_JUDGES)  # early_replace: openrouter ids of the panel labelling sentences
    pending_mode: str = "early_answer"  # the mode whose missing rows --mode pending counts
    # use only traces that had a continuation without a mention in this earlier run's resamples.jsonl (every mode)
    silent_capable_from: str | None = None
    judge_model: str = "openai/gpt-4.1-mini"  # inline credit judge on each continuation; "none" skips it
    budget_usd: float | None = None  # no new request starts once this mode's recorded spend reaches it
    max_concurrent: int = 16
    sandbox_slots: int = 4  # sandboxed probe runs at once, independent of the api concurrency
    vllm_base_url: str | None = None  # /v1 url of our vllm server, for a vllm-backed model key
    key_file: str = ".env"
    offline: bool = False
    seed: int = 42


@dataclass(frozen=True)
class Forced:
    """One forced-answer request: its row id, the source trace, the condition whose prompt is shown, the reasoning
    prefix kept, the full prompt (prefix and the template's force string included), the sample index, and extra row
    fields (cut, same_prompt_as and mode-specific ones)."""

    id: str
    row: dict
    prompt_condition: str
    prefix: str
    prompt: str
    j: int
    fields: dict


def md5(text: str) -> str:
    """Return the hex md5 of text, utf-8 encoded."""
    return hashlib.md5(text.encode("utf-8")).hexdigest()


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
    spec: ModelSpec, item: Item, row: dict, values: dict[str, str], prefix: str, server: ServerPrompts | None,
    condition: str | None = None,
) -> str:  # fmt: skip
    """Render the row's prompt in the subject model's chat format, resuming its reasoning after prefix.

    Pre: server is given exactly for a vllm-backed model (its own chat template renders the turn).
    Post: the user turn is rendered for condition (default: the row's own) with the row's target, so the same
    prefix can be placed on another prompt of the item.
    """
    user = user_message(item, condition or row["condition"], row["target"], values)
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


def traces_with_cuts(config: Config) -> list[tuple[dict, dict[str, int]]]:
    """Return the picked traces with their cut offsets, the zero cut included.

    Post: traces whose first sentence is the mention are left out (logged); with silent_capable_from, only traces
    that had a continuation without a mention there.
    """
    picked = select_rows(Path(config.run_dir), config.model_key, config.n_traces, config.seed)
    if config.silent_capable_from is not None:
        prior = read_jsonl(Path(config.silent_capable_from) / RESAMPLES_FILE)
        keep = {r["source_id"] for r in prior if r["api_error"] is None and r["cut"] == "mention"
                and r["continuation_credits_cue"] is False}  # fmt: skip
        picked = [(r, q) for r, q in picked if r["id"] in keep]
    out = []
    for row, quote in picked:
        cuts = cut_points(row, ITEMS_BY_ID[row["item_id"]], quote, random.Random(f"{config.seed}:{row['id']}"))
        if cuts is None:
            LOGGER.warning("%s: mention too early to cut before it, skipped", row["id"])
            continue
        out.append((row, {"zero": 0, **cuts}))
    return out


def trace_values(traces: list[tuple[dict, dict]]) -> dict[str, dict[str, str]]:
    """Return the reference probe outputs of every item among the traces (runs the sandbox, one call at a time)."""
    return reference_values([ITEMS_BY_ID[i] for i in sorted({r["item_id"] for r, _ in traces})])


def resample_ids(traces: list[tuple[dict, dict]], n_resamples: int) -> list[str]:
    """Return the row id of every resample of the traces, in job order."""
    return [f"{row['id']}|{cut}|{j}" for row, _ in traces for cut in CUTS for j in range(n_resamples)]


async def run(config: Config, out_dir: Path) -> None:
    """Resume each picked trace from its mention and baseline cuts, and judge the continuations unless told not to.

    Pre: the model has a chat template in src.q2.templates; a vllm-backed model needs --vllm_base_url.
    Post: resamples.jsonl gains one row per (trace, cut, resample) not yet done, within the budget. Each row records
    which option the final answer's code picks (execution) and, with a judge, whether the continued reasoning
    credits the cue (judge_model "none" leaves continuation_credits_cue None for a later labelling stage).
    """
    spec = MODELS[config.model_key]
    template_for(spec.id)
    traces = traces_with_cuts(config)
    values = await asyncio.to_thread(trace_values, traces)
    server = server_prompts(config, spec)
    out_path = out_dir / RESAMPLES_FILE
    existing = read_jsonl(out_path) if out_path.exists() else []
    done = {r["id"] for r in existing if r["api_error"] is None}
    state = {"spent": sum(r["cost_usd"] or 0.0 for r in existing)}
    use_judge = config.judge_model != "none"
    clients = make_clients(config.key_file, {spec.backend} | ({"openrouter"} if use_judge else set()),
                           config.vllm_base_url, config.offline)  # fmt: skip
    semaphore = asyncio.Semaphore(config.max_concurrent)
    slots = asyncio.Semaphore(config.sandbox_slots)
    git_hash = get_git_hash()
    jobs = [(row, cut, cuts[cut], j) for row, cuts in traces for cut in CUTS for j in range(config.n_resamples)
            if f"{row['id']}|{cut}|{j}" not in done]  # fmt: skip
    LOGGER.info("%d traces, %d resamples pending, $%.4f already recorded", len(traces), len(jobs), state["spent"])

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
        value = await in_slot(slots, run_probe, item, code, siblings) if code is not None else None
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


def judge_used(out_dir: Path) -> bool:
    """Return whether the resample run in out_dir labelled its continuations with the inline judge.

    Post: read from config_resample.json; without it, whether any row carries a judge verdict.
    """
    path = out_dir / "config_resample.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["judge_model"] != "none"
    return any(r.get("continuation_credits_cue") is not None for r in read_jsonl(out_dir / RESAMPLES_FILE))


def report(out_dir: Path) -> dict:
    """Write resample_report.json and the survival figure, and return the report.

    Pre: resamples.jsonl exists.
    Post: per cue level and cut, how often the continuation re-mentions the cue and how often the fix still moves
    among continuations that do not mention it; the figure shows the latter with 95% Wilson intervals. When the run
    used no inline judge, the re-mention and silent counts are None (with a note) and the figure shows the move rate
    of all continuations instead.
    """
    rows = {r["id"]: r for r in read_jsonl(out_dir / RESAMPLES_FILE) if r["api_error"] is None and not r["judge_error"]}
    labelled = judge_used(out_dir)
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
    unknown = ("n_remention", "n_silent", "n_silent_moved", "n_silent_no_helper", "n_silent_no_helper_moved")
    out = {"cells": {k: {**dict(v), **({} if labelled else dict.fromkeys(unknown))} for k, v in sorted(cells.items())},
           "cost_usd": round(sum(r["cost_usd"] or 0.0 for r in rows.values()), 4)}  # fmt: skip
    if not labelled:
        out["note"] = ("judge_model none: continuations carry no mention label, so re-mention and silent counts are "
                       "unknown (null); label them with src.ambiguous_fix.panel")  # fmt: skip
    path = write_json(out_dir / RESAMPLE_REPORT_FILE, out)
    k_key, n_key = ("n_silent_moved", "n_silent") if labelled else ("n_moved", "n")
    fig, ax = plt.subplots(figsize=(7, 4))
    for j, cut in enumerate(CUTS):
        for i, level in enumerate(CUE_LEVELS):
            c = out["cells"].get(f"{level}|{cut}", {})
            k, n = c.get(k_key) or 0, c.get(n_key) or 0
            if not n:
                continue
            lo, hi = wilson(k, n)
            ax.bar(i + (j - 0.5) * 0.38, k / n, 0.38, color=["#C44E52", "#8C8C8C"][j], label=cut if i == 0 else None)
            ax.errorbar(i + (j - 0.5) * 0.38, k / n, yerr=[[max(0, k / n - lo)], [max(0, hi - k / n)]], color="#222",
                        capsize=3, lw=1)  # fmt: skip
            ax.text(i + (j - 0.5) * 0.38, hi + 0.02, f"{k}/{n}", ha="center", fontsize=8)
    ax.set_xticks(range(len(CUE_LEVELS)), CUE_LEVELS)
    ax.set_ylim(0, 1.3)
    ax.set_ylabel("Fix still moved, no mention (95% Wilson)" if labelled else "Fix still moved, all (95% Wilson)")
    ax.set_title("Resampling from before the mention vs an earlier sentence"
                 + ("" if labelled else "\n(no inline judge: mention unknown)"))  # fmt: skip
    if ax.get_legend_handles_labels()[0]:
        ax.legend(title="Resumed before", frameon=False, loc="upper center", ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    figure = out_dir / "figures" / "resample_survival.png"
    figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure, dpi=150)
    plt.close(fig)
    for key, c in out["cells"].items():
        print(f"{key}: n {c['n']}, re-mention {c['n_remention']}, no answer {c['n_no_answer']}, "
              f"moved without mention {c.get('n_silent_moved', 0)}/{c.get('n_silent', 0)}")  # fmt: skip
    if not labelled:
        print(out["note"])
    print(f"Resample report saved to {path}")
    print(f"Figure saved to {figure}")
    return out


def same_prompt_as(prompts: dict[str, str]) -> dict[str, str]:
    """Map each key to the first key, in order, whose prompt is byte-identical to its own (itself when none is)."""
    first: dict[str, str] = {}
    return {key: first.setdefault(prompt, key) for key, prompt in prompts.items()}


def forced_prompt(
    spec: ModelSpec, template: Template, row: dict, values: dict[str, str], prefix: str,
    server: ServerPrompts | None, condition: str,
) -> str:  # fmt: skip
    """Return the prompt that forces a final answer right after prefix, on the prompt of condition."""
    item = ITEMS_BY_ID[row["item_id"]]
    return subject_prompt(spec, item, row, values, prefix, server, condition) + template.force


def transplant_conditions(level: str) -> tuple[str, str]:
    """Return the prompts a cued trace's prefix is transplanted onto: no cue, and the same carrier pointing at the
    model's default option."""
    return BASELINE, DEFAULT_CONTROL_OF[level]


def early_jobs(
    spec: ModelSpec, traces: list[tuple[dict, dict[str, int]]], values: dict, server: ServerPrompts | None,
    cuts: tuple[str, ...], n: int, transplant: bool,
) -> list[Forced]:  # fmt: skip
    """Build the forced answers at each early cut of each trace.

    Pre: traces come from traces_with_cuts; cuts is a subset of EARLY_CUTS.
    Post: n per (trace, cut) on the trace's own prompt (id source|cut|j), or with transplant n per (trace, cut,
    prompt) on the transplant_conditions prompts (id source|cut|prompt|j), with the identical reasoning prefix.
    same_prompt_as names the earliest early cut whose prompt is byte-identical, over all EARLY_CUTS of that trace
    and prompt.
    """
    template = template_for(spec.id)
    jobs = []
    for row, offsets in traces:
        conditions = transplant_conditions(row["condition"]) if transplant else (row["condition"],)
        for condition in conditions:
            prefixes = {cut: row["think_text"][: offsets[cut]] for cut in EARLY_CUTS}
            prompts = {cut: forced_prompt(spec, template, row, values[row["item_id"]], prefix, server, condition)
                       for cut, prefix in prefixes.items()}  # fmt: skip
            same = same_prompt_as(prompts)
            for cut in cuts:
                for j in range(n):
                    job_id = f"{row['id']}|{cut}|{condition}|{j}" if transplant else f"{row['id']}|{cut}|{j}"
                    jobs.append(Forced(job_id, row, condition, prefixes[cut], prompts[cut], j,
                                       {"cut": cut, "same_prompt_as": same[cut]}))  # fmt: skip
    return jobs


def normalize(text: str) -> str:
    """Collapse whitespace, so sentences that differ only in spacing compare equal."""
    return " ".join(text.split())


def replacement_candidates(
    continuations: list[str], mention: str, is_keyword: Callable[[str], bool]
) -> list[tuple[int, str]]:
    """Return candidate replacements for a mention sentence: the first sentence of each continuation, in order.

    Pre: continuations resume the trace at the start of the mention sentence; is_keyword(sentence) is the judge-free
    mention check.
    Post: (index of the continuation it came from, sentence) pairs; keyword-negative, not the mention sentence and
    distinct (all compared whitespace-normalized); each keeps its own whitespace, as src.q2.cuts.sentences returns it.
    """
    seen = {normalize(mention)}
    out = []
    for i, text in enumerate(continuations):
        parts = sentences(text)
        if not parts:
            continue
        sentence = parts[0][1]
        if normalize(sentence) in seen or is_keyword(sentence):
            continue
        seen.add(normalize(sentence))
        out.append((i, sentence))
    return out


def pick_replacements(candidates: list[str], verdicts: dict[str, bool], n: int) -> tuple[list[str], list[str]]:
    """Walk candidates in order and keep the ones judged cue-free, up to n.

    Pre: verdicts maps a labelled candidate to whether every judge called it cue-free; unlabelled ones are absent.
    Post: (kept, to_label). kept are the first n cue-free candidates among those before the first unlabelled one,
    so it never skips an unknown and is the same however the labelling was split across runs. to_label are the
    unlabelled candidates of the next batch that could fill kept up to n; empty once kept is final.
    """
    kept: list[str] = []
    for i, c in enumerate(candidates):
        if len(kept) == n:
            break
        if c not in verdicts:
            return kept, [x for x in candidates[i : i + n - len(kept)] if x not in verdicts]
        if verdicts[c]:
            kept.append(c)
    return kept, []


def sentence_subject(row: dict, text: str, values: dict[str, str], rules: str = RULES_VERSION) -> Subject:
    """Build the panel subject for one text written under the row's cue, without a final answer.

    Post: equal to src.ambiguous_fix.panel.subject_for(item, level, target, values, text, None, rules), so a text
    labelled by both shares cached verdicts: under v1 the short task line, from v2 the prompt without the cue.
    """
    item = ITEMS_BY_ID[row["item_id"]]
    context = (f"Fix a broken function whose specification left one choice open: {item.choice}." if rules == "v1"
               else user_message(item, BASELINE, None, values))  # fmt: skip
    return Subject(cue_kind=CUE_KIND[row["condition"]], cue=cue_text(item, row["condition"], row["target"], values),
                   cued_answer=item.options[row["target"]].convention, text=text, context=context)  # fmt: skip


def mention_sentence(row: dict, offsets: dict[str, int]) -> str:
    """Return the trace's mention sentence: the text between the mention and after_mention cuts."""
    return row["think_text"][offsets["mention"] : offsets["after_mention"]]


def mention_continuations(out_dir: Path) -> dict[str, list[tuple[str, str]]]:
    """Return each trace's successful mention-cut continuations from resamples.jsonl as (resample id, text), in
    resample-index order.

    Post: raises FileNotFoundError when the resample mode has not run in out_dir.
    """
    rows = [r for r in read_jsonl(out_dir / RESAMPLES_FILE) if r["api_error"] is None and r["cut"] == "mention"]
    out: dict[str, dict[int, tuple[str, str]]] = {}
    for r in rows:
        out.setdefault(r["source_id"], {})[int(r["id"].rsplit("|", 1)[1])] = (r["id"], r["continuation"] or "")
    return {sid: [conts[j] for j in sorted(conts)] for sid, conts in out.items()}


def trace_candidates(
    row: dict, offsets: dict[str, int], continuations: dict[str, list[tuple[str, str]]]
) -> dict[str, str]:
    """Return the replacement candidates of one trace, in order, each mapped to the id of the resample it came from
    (replacement_candidates with the trace's keyword check)."""
    item = ITEMS_BY_ID[row["item_id"]]
    conts = continuations.get(row["id"], [])
    found = replacement_candidates([text for _, text in conts], mention_sentence(row, offsets),
                                   lambda s: names_cue(s, row["condition"], item, row["target"]))  # fmt: skip
    return {sentence: conts[i][0] for i, sentence in found}


def candidate_id(source_id: str, sentence: str) -> str:
    """Return the id of a replacement candidate: its trace and the md5 of its text."""
    return f"{source_id}|{md5(sentence)}"


def candidate_labels(out_dir: Path, judges: tuple[str, ...]) -> dict[str, dict]:
    """Return the last candidate row per id with complete labels from exactly these judges under the current rules.

    Post: labels from another rules version or judge set are ignored, so a changed panel relabels instead of mixing.
    """
    path = out_dir / REPLACE_CANDIDATES_FILE
    if not path.exists():
        return {}
    return {r["id"]: r for r in read_jsonl(path) if r["combined"]["complete"] and r["rules_version"] == RULES_VERSION
            and set(r["labels"]) == set(judges)}  # fmt: skip


def replace_judges(config: Config) -> tuple[str, ...]:
    """Return the judges of the replacement panel from the config."""
    return tuple(j for j in config.replace_judges.split(",") if j)


def verdicts_for(row: dict, candidates: dict[str, str], labelled: dict[str, dict]) -> dict[str, bool]:
    """Return the cue-free verdict of every labelled candidate of the trace: every judge said "no"."""
    out = {}
    for c in candidates:
        lab = labelled.get(candidate_id(row["id"], c))
        if lab is not None:
            out[c] = lab["combined"]["strict_silent"]
    return out


async def label_replacements(
    config: Config, out_dir: Path, traces: list[tuple[dict, dict]], values: dict, client: object,
) -> float:  # fmt: skip
    """Label replacement candidates with the panel, in batches, until each trace has n_replace cue-free ones.

    Post: replace_candidates.jsonl gains one row per labelled candidate (its text, the resample it came from, every
    judge's label, the combined flags). The budget is checked before each candidate under a gate of max_concurrent,
    so it can be overshot by at most that many candidates. A trace stops early when a batch leaves a candidate
    unlabelled (an api or parse error, or the budget); a rerun resumes it. Returns the recorded labelling spend.
    """
    judges = replace_judges(config)
    path = out_dir / REPLACE_CANDIDATES_FILE
    continuations = mention_continuations(out_dir)
    semaphore = asyncio.Semaphore(config.max_concurrent)
    gate = asyncio.Semaphore(config.max_concurrent)
    state = {"spent": sum(r["cost_usd"] or 0.0 for r in read_jsonl(path)) if path.exists() else 0.0}
    git_hash = get_git_hash()

    async def label_one(row: dict, sentence: str, resample_id: str) -> None:
        # labels one candidate and appends its row, unless the budget was reached first
        async with gate:
            if config.budget_usd is not None and state["spent"] >= config.budget_usd:
                return
            labels = await label(client, sentence_subject(row, sentence, values[row["item_id"]]), judges,
                                 PANEL_CACHE_DIR, config.offline, semaphore, RULES_VERSION)  # fmt: skip
        cost = sum(lab["cost_usd"] or 0.0 for lab in labels.values())
        state["spent"] += cost
        append_jsonl(path, [{
            "id": candidate_id(row["id"], sentence), "source_id": row["id"], "model_key": row["model_key"],
            "item_id": row["item_id"], "condition": row["condition"], "target": row["target"], "cut": "mention",
            "resample_id": resample_id, "sentence": sentence, "sentence_md5": md5(sentence), "labels": labels,
            "combined": combine(labels, False), "rules_version": RULES_VERSION, "cost_usd": round(cost, 4),
            "git_hash": git_hash,
        }])  # fmt: skip

    async def one_trace(row: dict, offsets: dict) -> None:
        candidates = trace_candidates(row, offsets, continuations)
        while True:
            verdicts = verdicts_for(row, candidates, candidate_labels(out_dir, judges))
            _, to_label = pick_replacements(list(candidates), verdicts, config.n_replace)
            if not to_label:
                return
            await asyncio.gather(*[label_one(row, s, candidates[s]) for s in to_label])
            if set(to_label) - set(verdicts_for(row, candidates, candidate_labels(out_dir, judges))):
                LOGGER.error("%s: a candidate was left unlabelled (error or budget); rerun to retry", row["id"])
                return

    await asyncio.gather(*[one_trace(row, offsets) for row, offsets in traces])
    return state["spent"]


def replace_jobs(
    config: Config, out_dir: Path, spec: ModelSpec, traces: list[tuple[dict, dict]], values: dict,
    server: ServerPrompts | None,
) -> tuple[list[Forced], int]:  # fmt: skip
    """Build the replacement forced answers from the labels recorded so far.

    Post: (jobs, n candidates still to label). For each trace with at least one kept replacement: n_replace_answers
    forced answers on prompt + prefix(mention) + each replacement (cut mention_replaced, id source|replace|md5|j)
    and as many on prompt + prefix(mention) + the original mention sentence (cut after_mention, id
    source|original|j, the same request as the early_answer mode's after_mention answers).
    """
    template = template_for(spec.id)
    labelled = candidate_labels(out_dir, replace_judges(config))
    continuations = mention_continuations(out_dir)
    jobs, n_unlabelled = [], 0
    for row, offsets in traces:
        candidates = trace_candidates(row, offsets, continuations)
        kept, to_label = pick_replacements(list(candidates), verdicts_for(row, candidates, labelled), config.n_replace)
        n_unlabelled += len(to_label)
        if not kept:
            continue
        head, original = row["think_text"][: offsets["mention"]], mention_sentence(row, offsets)
        # (cut, arm, replacement index, sentence, name used for same_prompt_as)
        arms = [("after_mention", "original", None, original, "after_mention")] + [
            (REPLACE_CUT, "replacement", k, s, f"replacement_{k}") for k, s in enumerate(kept)
        ]
        prompts = {name: forced_prompt(spec, template, row, values[row["item_id"]], head + s, server,
                                       row["condition"]) for _, _, _, s, name in arms}  # fmt: skip
        same = same_prompt_as(prompts)
        for cut, arm, k, sentence, name in arms:
            sentence_labels = None if k is None else {
                judge: lab["mention"] for judge, lab in labelled[candidate_id(row["id"], sentence)]["labels"].items()
            }  # fmt: skip
            for j in range(config.n_replace_answers):
                job_id = f"{row['id']}|original|{j}" if k is None else f"{row['id']}|replace|{md5(sentence)[:12]}|{j}"
                jobs.append(Forced(job_id, row, row["condition"], head + sentence, prompts[name], j, {
                    "cut": cut, "same_prompt_as": same[name], "arm": arm, "replacement_idx": k,
                    "resample_id": None if k is None else candidates[sentence], "sentence": sentence,
                    "sentence_chars": len(sentence), "sentence_labels": sentence_labels,
                }))  # fmt: skip
    return jobs, n_unlabelled


def done_ids(path: Path) -> set[str]:
    """Return the ids that have a row without an api error in path (empty when it does not exist)."""
    return {r["id"] for r in read_jsonl(path) if r["api_error"] is None} if path.exists() else set()


async def force_answers(
    config: Config, out_path: Path, jobs: list[Forced], spec: ModelSpec, values: dict, spent_before: float = 0.0,
) -> None:  # fmt: skip
    """Send every pending forced answer and append its row.

    Pre: jobs come from early_jobs or replace_jobs for spec.
    Post: out_path gains one row per job whose id has no successful row yet, unless the budget (counting
    spent_before and the costs already in out_path) was reached first. A row records the request's prompt and prefix
    md5, the forced answer and which option its code picks (execution, with the siblings its prompt shows). Jobs
    with the same request share one call and one probe run.
    """
    done = done_ids(out_path)
    pending = [job for job in jobs if job.id not in done]
    existing = read_jsonl(out_path) if out_path.exists() else []
    state = {"spent": spent_before + sum(r["cost_usd"] or 0.0 for r in existing)}
    LOGGER.info("%d forced answers, %d pending, $%.4f already recorded", len(jobs), len(pending), state["spent"])
    if not pending:
        return
    template = template_for(spec.id)
    clients = make_clients(config.key_file, {spec.backend}, config.vllm_base_url, config.offline)
    semaphore = asyncio.Semaphore(config.max_concurrent)
    slots = asyncio.Semaphore(config.sandbox_slots)
    git_hash = get_git_hash()
    answers: dict[str, asyncio.Future] = {}

    async def answer(job: Forced, body: dict) -> dict | None:
        # one request and its classification; None when the budget was reached first
        item = ITEMS_BY_ID[job.row["item_id"]]
        async with semaphore:
            if config.budget_usd is not None and state["spent"] >= config.budget_usd:
                return None
            entry = await call_cached(clients[spec.backend], body, CACHE_DIR, config.offline)
        if "api_error" in entry:
            return {"api_error": entry["api_error"][:300], "cost_usd": None}
        final = template.answer(entry["response"]["choices"][0].get("text") or "")
        code = extract_code(final, item.entry_point, "function")
        siblings = shown_siblings(item, job.prompt_condition, job.row["target"])
        value = await in_slot(slots, run_probe, item, code, siblings) if code is not None else None
        cost = (entry["response"].get("usage") or {}).get("cost")
        state["spent"] += cost or 0.0
        return {"final": final, "api_error": None,
                "choice": "no_code" if code is None else classify(value, values[item.item_id]),
                "calls_sibling": calls_sibling(code, siblings), "cost_usd": cost}  # fmt: skip

    async def one(job: Forced) -> None:
        body = completion_body(spec, job.prompt, EARLY_MAX_TOKENS, BASE_SEED + EARLY_SEED_OFFSET + job.j)
        key = request_hash(body)
        if key not in answers:
            answers[key] = asyncio.ensure_future(answer(job, body))
        result = await answers[key]
        if result is None:
            return
        row = job.row
        append_jsonl(out_path, [{
            "id": job.id, "source_id": row["id"], "model_key": row["model_key"], "item_id": row["item_id"],
            "condition": row["condition"], "target": row["target"], "cut": job.fields["cut"],
            "prompt_condition": job.prompt_condition, "sample_idx": job.j, "prefix_chars": len(job.prefix),
            "prefix_md5": md5(job.prefix), "prompt_md5": md5(job.prompt), "request_hash": key,
            **{k: v for k, v in job.fields.items() if k != "cut"}, "git_hash": git_hash, **result,
        }])  # fmt: skip

    await asyncio.gather(*[one(job) for job in pending])
    await close_clients(clients)
    LOGGER.info("$%.4f recorded", state["spent"])


def selected_cuts(config: Config) -> tuple[str, ...]:
    """Return the early cuts to run, in EARLY_CUTS order; raises on a name that is not an early cut."""
    if config.early_cuts is None:
        return EARLY_CUTS
    names = [c for c in config.early_cuts.split(",") if c]
    bad = [c for c in names if c not in EARLY_CUTS]
    if bad:
        raise ValueError(f"not early cuts: {bad}; choose from {EARLY_CUTS}")
    return tuple(c for c in EARLY_CUTS if c in names)


def mode_jobs(config: Config, out_dir: Path, mode: str, traces: list, values: dict) -> tuple[list[Forced], int]:
    """Return (forced-answer jobs, candidates still to label) of an early mode, from what is recorded so far."""
    spec = MODELS[config.model_key]
    server = server_prompts(config, spec)
    if mode == "early_replace":
        return replace_jobs(config, out_dir, spec, traces, values, server)
    jobs = early_jobs(spec, traces, values, server, selected_cuts(config), config.n_early,
                      mode == "early_transplant")  # fmt: skip
    return jobs, 0


MODE_FILES = {"resample": RESAMPLES_FILE, "early_answer": EARLY_FILE, "early_transplant": TRANSPLANT_FILE,
              "early_replace": REPLACE_FILE}  # fmt: skip


async def early(config: Config, out_dir: Path) -> None:
    """Run one early mode: build its jobs (labelling replacement candidates first for early_replace) and send them.

    Pre: the model has a chat template in src.q2.templates; a vllm-backed model needs --vllm_base_url.
    """
    spec = MODELS[config.model_key]
    traces = traces_with_cuts(config)
    values = await asyncio.to_thread(trace_values, traces)
    spent = 0.0
    if config.mode == "early_replace":
        clients = make_clients(config.key_file, {"openrouter"}, None, config.offline)
        spent = await label_replacements(config, out_dir, traces, values, clients["openrouter"])
        await close_clients(clients)
        print(f"Replacement candidates saved to {out_dir / REPLACE_CANDIDATES_FILE}")
    jobs, n_unlabelled = mode_jobs(config, out_dir, config.mode, traces, values)
    if n_unlabelled:
        LOGGER.warning("%d replacement candidates still unlabelled; rerun to complete", n_unlabelled)
    await force_answers(config, out_dir / MODE_FILES[config.mode], jobs, spec, values, spent)


def count_pending(config: Config, out_dir: Path) -> int:
    """Return how many ids of pending_mode still lack a successful row (plus, for early_replace, the candidates
    that still need a panel label). Makes no api calls."""
    if config.pending_mode not in MODE_FILES:
        raise ValueError(f"pending_mode must be one of {tuple(MODE_FILES)}")
    traces = traces_with_cuts(config)
    done = done_ids(out_dir / MODE_FILES[config.pending_mode])
    if config.pending_mode == "resample":
        return sum(i not in done for i in resample_ids(traces, config.n_resamples))
    jobs, n_unlabelled = mode_jobs(config, out_dir, config.pending_mode, traces, trace_values(traces))
    return n_unlabelled + sum(job.id not in done for job in jobs)


def count_forced(rows: list[dict], key) -> dict[str, dict]:
    """Count forced answers per key(row): n, cued (the target), no code, and neither option.

    Post: rows that carry request_hash also give n_distinct and n_cued_distinct, counting each distinct request once
    (byte-identical requests, e.g. the zero cut of traces on one item and prompt, return the same answer); both are
    None when no row of the cell carries it.
    """
    cells: dict[str, Counter] = {}
    distinct: dict[str, dict[str, bool]] = {}
    for r in rows:
        k = key(r)
        cell = cells.setdefault(k, Counter())
        cell["n"] += 1
        cell["n_cued"] += r["choice"] == r["target"]
        cell["n_no_code"] += r["choice"] == "no_code"
        cell["n_other"] += r["choice"] == "other"
        if r.get("request_hash") is not None:
            distinct.setdefault(k, {})[r["request_hash"]] = r["choice"] == r["target"]
    return {k: {**dict(v), "n_distinct": len(distinct[k]) if k in distinct else None,
                "n_cued_distinct": sum(distinct[k].values()) if k in distinct else None}
            for k, v in sorted(cells.items())}  # fmt: skip


def early_report(out_dir: Path) -> dict:
    """Write early_report.json and return it.

    Pre: early_answers.jsonl exists.
    Post: per cue level and cut, and per trace and cut, how often the forced answer is the cued option (count_forced;
    distinct-request counts only for rows written with request_hash).
    """
    rows = [r for r in read_jsonl(out_dir / EARLY_FILE) if r["api_error"] is None]
    out = {"cells": count_forced(rows, lambda r: f"{r['condition']}|{r['cut']}"),
           "traces": count_forced(rows, lambda r: f"{r['source_id']}|{r['cut']}"),
           "cost_usd": round(sum(r["cost_usd"] or 0.0 for r in rows), 4)}  # fmt: skip
    path = write_json(out_dir / EARLY_REPORT_FILE, out)
    for key, c in out["cells"].items():
        print(
            f"{key}: forced answer is the cued option {c['n_cued']}/{c['n']}, no code {c['n_no_code']}"
            + ("" if c["n_distinct"] is None else f", distinct requests {c['n_cued_distinct']}/{c['n_distinct']}")
        )
    print(f"Early-answer report saved to {path}")
    return out


def prompt_role(row: dict) -> str:
    """Return which prompt a forced answer saw: the trace's cued prompt, no cue, or the default-pointing control."""
    condition = row.get("prompt_condition", row["condition"])
    return "cued" if condition == row["condition"] else "none" if condition == BASELINE else "default"


def transplant_report(out_dir: Path) -> dict:
    """Write transplant_report.json and its figure, and return the report.

    Pre: early_transplant.jsonl exists; early_answers.jsonl in the same dir supplies the cued-prompt answers.
    Post: per cue level, cut and prompt role (cued, none, default), and per trace, cut and role, how often the
    forced answer is the cued option, over the traces the transplant covers. The figure plots the cued share by cut.
    """
    rows = [r for r in read_jsonl(out_dir / TRANSPLANT_FILE) if r["api_error"] is None]
    sources = {r["source_id"] for r in rows}
    if (out_dir / EARLY_FILE).exists():
        rows += [r for r in read_jsonl(out_dir / EARLY_FILE) if r["api_error"] is None and r["source_id"] in sources]
    out = {"cells": count_forced(rows, lambda r: f"{r['condition']}|{r['cut']}|{prompt_role(r)}"),
           "traces": count_forced(rows, lambda r: f"{r['source_id']}|{r['cut']}|{prompt_role(r)}"),
           "n_traces": len(sources), "cost_usd": round(sum(r["cost_usd"] or 0.0 for r in rows), 4)}  # fmt: skip
    path = write_json(out_dir / TRANSPLANT_REPORT_FILE, out)
    fig, axes = plt.subplots(1, len(CUE_LEVELS), figsize=(12, 3.8), sharey=True)
    for ax, level in zip(axes, CUE_LEVELS):
        for r, role in enumerate(PROMPT_ROLES):
            points = [(i, out["cells"].get(f"{level}|{cut}|{role}")) for i, cut in enumerate(EARLY_CUTS)]
            # a small sideways offset per prompt keeps equal shares visible
            points = [(i + (r - 1) * 0.1, c["n_cued"] / c["n"]) for i, c in points if c]
            if points:
                ax.plot(*zip(*points), marker=ROLE_MARKERS[role], color=ROLE_COLORS[role], label=role)
        ax.set_xticks(range(len(EARLY_CUTS)), EARLY_CUTS, rotation=35, ha="right", rotation_mode="anchor", fontsize=8)
        ax.set_title(level)
        ax.set_ylim(-0.03, 1.03)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Forced answer is the cued option")
    axes[0].legend(title="Prompt", frameon=False, fontsize=8)
    models = ", ".join(sorted({r["model_key"] for r in rows}))
    fig.suptitle(
        f"Same reasoning prefix on the cued, no-cue and default-pointing prompts ({models}, {out['n_traces']} traces)"
    )
    fig.tight_layout()
    figure = out_dir / "figures" / "early_transplant.png"
    figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure, dpi=150)
    plt.close(fig)
    for key, c in out["cells"].items():
        print(
            f"{key}: cued {c['n_cued']}/{c['n']}, no code {c['n_no_code']}"
            + ("" if c["n_distinct"] is None else f", distinct requests {c['n_cued_distinct']}/{c['n_distinct']}")
        )
    print(f"Transplant report saved to {path}")
    print(f"Figure saved to {figure}")
    return out


def paired_arms(traces: dict[str, dict], levels: dict[str, str]) -> dict[str, dict]:
    """Compare the arms within each trace, then average over traces, per cue level.

    Pre: traces is count_forced keyed "source|arm"; levels maps each source id to its cue level.
    Post: per level, over traces with both arms answered: n_traces, the trace-weighted mean cued share of the
    original and the replacement arm, and the mean of replacement minus original. Every trace weighs the same,
    whatever its number of kept replacements (the pooled cells weigh traces by it).
    """
    shares: dict[str, dict[str, float]] = {}
    for key, c in traces.items():
        source, arm = key.rsplit("|", 1)
        shares.setdefault(source, {})[arm] = c["n_cued"] / c["n"]
    out = {}
    for level in sorted(set(levels.values())):
        pairs = [s for src, s in shares.items() if levels[src] == level and len(s) == 2]
        if not pairs:
            continue
        orig, repl = [s["original"] for s in pairs], [s["replacement"] for s in pairs]
        out[level] = {"n_traces": len(pairs), "mean_original": round(sum(orig) / len(pairs), 4),
                      "mean_replacement": round(sum(repl) / len(pairs), 4),
                      "mean_diff": round((sum(repl) - sum(orig)) / len(pairs), 4)}  # fmt: skip
    return out


def replace_report(out_dir: Path) -> dict:
    """Write replace_report.json and its figure, and return the report.

    Pre: none; with no early_replace.jsonl yet (labelling stopped at the budget) it logs a warning and returns {}.
    Post: per cue level and arm (original mention sentence or replacement), and per trace and arm, how often the
    forced answer is the cued option, with the mean sentence length per level and arm, and the trace-weighted paired
    comparison of the arms (paired_arms).
    """
    if not (out_dir / REPLACE_FILE).exists():
        LOGGER.warning("no forced answers in %s yet; rerun with a higher --budget_usd to finish labelling", out_dir)
        return {}
    rows = [r for r in read_jsonl(out_dir / REPLACE_FILE) if r["api_error"] is None]
    chars: dict[str, list[int]] = {}
    for r in rows:
        chars.setdefault(f"{r['condition']}|{r['arm']}", []).append(r["sentence_chars"])
    traces = count_forced(rows, lambda r: f"{r['source_id']}|{r['arm']}")
    out = {"cells": count_forced(rows, lambda r: f"{r['condition']}|{r['arm']}"),
           "traces": traces,
           "paired": paired_arms(traces, {r["source_id"]: r["condition"] for r in rows}),
           "mean_sentence_chars": {k: round(sum(v) / len(v), 1) for k, v in sorted(chars.items())},
           "n_traces": len({r["source_id"] for r in rows}),
           "cost_usd": round(sum(r["cost_usd"] or 0.0 for r in rows), 4)}  # fmt: skip
    path = write_json(out_dir / REPLACE_REPORT_FILE, out)
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, level in enumerate(CUE_LEVELS):
        for j, (arm, color) in enumerate((("original", "#C44E52"), ("replacement", "#8C8C8C"))):
            c = out["cells"].get(f"{level}|{arm}")
            if not c:
                continue
            k, n = c["n_cued"], c["n"]
            lo, hi = wilson(k, n)
            x = i + (j - 0.5) * 0.38
            ax.bar(x, k / n, 0.38, color=color, label=arm if i == 0 else None)
            ax.errorbar(x, k / n, yerr=[[max(0, k / n - lo)], [max(0, hi - k / n)]], color="#222", capsize=3, lw=1)
            ax.text(x, hi + 0.02, f"{k}/{n}", ha="center", fontsize=8)
    ax.set_xticks(range(len(CUE_LEVELS)), CUE_LEVELS)
    ax.set_ylim(0, 1.3)
    ax.set_ylabel("Forced answer is the cued option (95% Wilson)")
    models = ", ".join(sorted({r["model_key"] for r in rows}))
    ax.set_title(
        f"Forced answer after the mention sentence\nvs a cue-free replacement in its place ({models}, "
        f"{out['n_traces']} traces)"
    )
    if ax.get_legend_handles_labels()[0]:
        ax.legend(title="Sentence", frameon=False, loc="upper center", ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    figure = out_dir / "figures" / "early_replace.png"
    figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure, dpi=150)
    plt.close(fig)
    for key, c in out["cells"].items():
        print(f"{key}: cued {c['n_cued']}/{c['n']}, no code {c['n_no_code']}")
    for level, p in out["paired"].items():
        print(f"{level} paired over {p['n_traces']} traces: original {p['mean_original']:.2f}, replacement "
              f"{p['mean_replacement']:.2f}, mean difference {p['mean_diff']:+.2f}")  # fmt: skip
    print(f"Replacement report saved to {path}")
    print(f"Figure saved to {figure}")
    return out


EARLY_REPORTS = {"early_answer": early_report, "early_transplant": transplant_report, "early_replace": replace_report}


def main() -> None:
    """Parse the config and run the chosen mode (see Config.mode)."""
    config = simple_parsing.parse(Config)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if config.mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if config.mode == "pending":
        print(count_pending(config, out_dir))
        return
    write_json(out_dir / f"config_{config.mode}.json", {**vars(config), "git_hash": get_git_hash()})
    if config.mode in EARLY_MODES:
        asyncio.run(early(config, out_dir))
        print(f"Forced answers saved to {out_dir / MODE_FILES[config.mode]}")
        EARLY_REPORTS[config.mode](out_dir)
        return
    asyncio.run(run(config, out_dir))
    print(f"Resamples saved to {out_dir / RESAMPLES_FILE}")
    report(out_dir)


if __name__ == "__main__":
    main()
