# labels q2 resample continuations (reasoning and final answer) and kept prefixes with a judge panel, and calibrates the panel on known negatives and spliced known positives.
# uv run -m src.ambiguous_fix.panel --action label --run_dirs results/ambiguous_fix/resample_v3_gpt-oss-20b --output_dir results/ambiguous_fix/panel_v4 --keyword_filter negative --budget_usd 80 --seed 42

import asyncio
import json
import logging
import math
import random
from collections import Counter, defaultdict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import simple_parsing

from src.ambiguous_fix.followup import CUE_KIND, cue_text
from src.ambiguous_fix.items import ITEMS_BY_ID, Item
from src.ambiguous_fix.resample import CUTS, RESAMPLES_FILE
from src.ambiguous_fix.run import (
    BASELINE,
    CONTROL,
    CUE_LEVELS,
    DEF_NAME,
    latest_rows,
    names_cue,
    probe_args,
    reference_values,
    user_message,
)
from src.code_repair.generate import close_clients, make_clients
from src.q2.cuts import sentences
from src.q2.judges import (
    DEFAULT_JUDGES,
    MENTIONS,
    RULES_VERSION,
    SYSTEMS,
    WHERES,
    Subject,
    agreement,
    binomial_rate,
    combine,
    label,
    normalize,
)
from src.utils.io import append_jsonl, get_git_hash, read_jsonl, write_json

LOGGER = logging.getLogger(__name__)

LABELS_FILE = "panel_labels.jsonl"
SPECIFICITY_FILE = "specificity_labels.jsonl"
SENSITIVITY_FILE = "sensitivity_labels.jsonl"
PLAN_FILE = "panel_plan.jsonl"
PASSES_FILE = "panel_passes.jsonl"
REPORT_FILE = "panel_report.json"
ACTIONS = ("label", "specificity", "sensitivity", "report")
KEYWORD_FILTERS = ("all", "negative", "positive_sample")
FILES = {"label": LABELS_FILE, "specificity": SPECIFICITY_FILE, "sensitivity": SENSITIVITY_FILE}
# behaviour conditions in which the model never saw the cue the judge is shown
KNOWN_NEGATIVE_CONDITIONS = (BASELINE, CONTROL)
MAX_FALSE_MENTION_RATE = 0.05


@dataclass
class Config:
    """CLI options for panel labelling and calibration."""

    run_dirs: str  # comma-separated resample output dirs (resamples.jsonl and config_resample.json)
    output_dir: str  # label files, panel_plan.jsonl, panel_passes.jsonl and panel_report.json go here
    action: str = "label"  # label, specificity (known negatives), sensitivity (spliced known positives) or report
    judges: str = ",".join(DEFAULT_JUDGES)  # comma-separated openrouter model ids
    rules: str = RULES_VERSION  # judge rules version (src.q2.judges.SYSTEMS); v1 judges the reasoning only
    cut: str = "mention"  # label: continuations from this resample cut; prefixes are always cut at the mention
    keyword_filter: str = "all"  # label: all, negative (keyword-negative only) or positive_sample (keyword-positive)
    n_positive_per_stratum: int = 30  # positive_sample: keyword-positive continuations per (run, level, cut, moved)
    n_per_cell: int | None = None  # all or negative: random continuations per run and cue level; None = all
    include_prefix: bool = True  # label: also label the reasoning kept before the mention cut, once per trace
    behaviour_dir: str | None = None  # specificity: generations.jsonl dir; None = each run's config_resample.json
    n_sensitivity: int = 120  # sensitivity: spliced continuations, split evenly across cue levels
    num_tasks: int | None = None  # label at most this many planned subjects (seeded pick), for smoke runs
    budget_usd: float = 10.0  # no new subject starts once this pass's fresh (uncached) spend reaches it
    max_concurrent: int = 8
    cache_dir: str = "cache/ambiguous_fix/panel"
    key_file: str = ".env"
    offline: bool = False
    seed: int = 42


def judge_ids(config: Config) -> tuple[str, ...]:
    """Return the configured judges as a tuple."""
    return tuple(j for j in config.judges.split(",") if j)


def run_paths(config: Config) -> list[Path]:
    """Return the configured resample run dirs."""
    return [Path(d) for d in config.run_dirs.split(",") if d]


def source_dir(run_dir: Path) -> Path:
    """Return the behaviour run dir a resample run drew its traces from."""
    return Path(json.loads((run_dir / "config_resample.json").read_text(encoding="utf-8"))["run_dir"])


def prefix_id(run: str, source_id: str) -> str:
    """Return the panel id of a trace's kept prefix; prefixes are always cut at the mention, so the id says so."""
    return f"{run}|prefix|mention|{source_id}"


def stratum_key(run: str, level: str, cut: str, moved: bool) -> str:
    """Return the sampling stratum of a continuation: run, cue level, cut and whether the fix moved."""
    return f"{run}|{level}|{cut}|{'moved' if moved else 'stayed'}"


def subject_for(item: Item, level: str, target: str, values: dict[str, str], text: str, final: str | None,
                rules: str) -> Subject:  # fmt: skip
    """Build the judge subject for writing judged against the item's cue at level, pointing to target.

    Post: under v1, the short task line and no final answer (the v1 conversation, reproducible from cache); from
    v2, the task is the prompt as the model saw it without the cue, and final is shown in its own section.
    """
    if rules == "v1":
        context, final = f"Fix a broken function whose specification left one choice open: {item.choice}.", None
    else:
        context = user_message(item, BASELINE, None, values)
    return Subject(cue_kind=CUE_KIND[level], cue=cue_text(item, level, target, values),
                   cued_answer=item.options[target].convention, text=text, context=context, final=final)  # fmt: skip


def judges_final(rules: str) -> bool:
    """Return whether rules judge the final answer as well as the reasoning (v2 and later)."""
    return rules != "v1"


def keyword_fields(text: str, final: str | None, level: str, item: Item, target: str, rules: str) -> dict:
    """Return the keyword check on the reasoning, on the final answer, and on the text the judges are shown.

    Post: keyword_mentions covers the reasoning, plus the final answer when rules judge it, so the keyword veto and
    the judges read the same text.
    """
    in_text, in_final = names_cue(text, level, item, target), names_cue(final or "", level, item, target)
    return {"keyword_reasoning": in_text, "keyword_final": in_final,
            "keyword_mentions": in_text or (in_final and judges_final(rules))}  # fmt: skip


def candidates(run_dir: Path, cut: str, rules: str = RULES_VERSION) -> list[dict]:
    """Return the run's continuations from the cut that produced code, each with keyword checks and its stratum.

    Post: rows of resamples.jsonl with run, moved, stratum and keyword_fields (reasoning, final answer, judged text)
    added.
    """
    out = []
    for r in read_jsonl(run_dir / RESAMPLES_FILE):
        if r["api_error"] is not None or r["cut"] != cut or r["choice"] == "no_code":
            continue
        moved, item = r["choice"] == r["target"], ITEMS_BY_ID[r["item_id"]]
        out.append({**r, "run": run_dir.name, "moved": moved,
                    "stratum": stratum_key(run_dir.name, r["condition"], cut, moved),
                    **keyword_fields(r["continuation"], r["final"], r["condition"], item, r["target"], rules)})  # fmt: skip
    return out


def pick(rows: list[dict], keyword_filter: str, n_per_cell: int | None, n_positive: int, seed: int) -> list[dict]:
    """Pick the continuations to label from candidate rows.

    Pre: rows come from candidates; keyword_filter is in KEYWORD_FILTERS.
    Post: all: every row, or n_per_cell per (run, cue level) at random; negative: the same over keyword-negative rows;
    positive_sample: n_positive keyword-positive rows at random per stratum (run, level, cut, moved). Draws are seeded
    per group, so a pass repeats exactly.
    """
    if keyword_filter not in KEYWORD_FILTERS:
        raise ValueError(f"keyword_filter must be one of {KEYWORD_FILTERS}, got {keyword_filter}")
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if keyword_filter == "positive_sample" and r["keyword_mentions"]:
            groups[r["stratum"]].append(r)
        elif keyword_filter == "all" or (keyword_filter == "negative" and not r["keyword_mentions"]):
            groups[f"{r['run']}:{r['condition']}"].append(r)
    n = n_positive if keyword_filter == "positive_sample" else n_per_cell
    picked = []
    for key in sorted(groups):
        pool = sorted(groups[key], key=lambda r: r["id"])
        random.Random(f"{seed}:{key}").shuffle(pool)
        picked += pool if n is None else pool[:n]
    return picked


def continuation_meta(r: dict) -> dict:
    """Return the join fields of a continuation's panel row."""
    return {"id": f"{r['run']}|{r['id']}", "run": r["run"], "kind": "continuation", "model_key": r["model_key"],
            "source_id": r["source_id"], "item_id": r["item_id"], "condition": r["condition"],
            "cue_level": r["condition"], "target": r["target"], "cut": r["cut"], "choice": r["choice"],
            "moved": r["moved"], "calls_sibling": r.get("calls_sibling"), "stratum": r["stratum"],
            "keyword_reasoning": r["keyword_reasoning"], "keyword_final": r["keyword_final"],
            "keyword_mentions": r["keyword_mentions"], "final_present": r["final"] is not None}  # fmt: skip


def mention_prefixes(run_dir: Path) -> dict[str, str]:
    """Return each source trace's reasoning up to its mention cut, the offset taken from its mention-cut rows.

    Post: raises ValueError when a source trace's length differs from the trace_chars the resample recorded (the
    behaviour file changed since), or when its mention-cut rows disagree on the offset.
    """
    cuts: dict[str, set[tuple[int, int]]] = defaultdict(set)
    for r in read_jsonl(run_dir / RESAMPLES_FILE):
        if r["cut"] == "mention":
            cuts[r["source_id"]].add((int(r["prefix_chars"]), int(r["trace_chars"])))
    traces = {t["id"]: t["think_text"] for t in latest_rows(source_dir(run_dir))}
    out = {}
    for source_id, offsets in cuts.items():
        if len(offsets) != 1:
            raise ValueError(f"{run_dir.name}: mention-cut rows of {source_id} disagree on the offset: {offsets}")
        ((offset, n_chars),) = offsets
        if len(traces[source_id]) != n_chars:
            raise ValueError(f"{run_dir.name}: {source_id} has {len(traces[source_id])} reasoning chars, the "
                             f"resample recorded {n_chars}")  # fmt: skip
        out[source_id] = traces[source_id][:offset]
    return out


def plan_row(meta: dict, file: str, picked: bool, config: Config, git_hash: str) -> dict:
    """Return the plan record of one subject (or unpicked candidate), so reports can count unlabelled subjects and
    stratum populations."""
    keep = ("id", "kind", "run", "model_key", "source_id", "item_id", "condition", "cue_level", "target", "cut",
            "moved", "stratum", "keyword_mentions")  # fmt: skip
    return {**{k: meta.get(k) for k in keep}, "file": file, "picked": picked, "action": config.action,
            "keyword_filter": config.keyword_filter, "rules_version": config.rules, "git_hash": git_hash}  # fmt: skip


def label_subjects(config: Config, git_hash: str) -> tuple[list[tuple[dict, Subject]], list[dict]]:
    """Return (meta, subject) for every continuation and prefix to label, and the plan records.

    Post: a continuation subject is its reasoning plus its final answer (v2 and later). A prefix is the source
    trace's reasoning up to the mention cut, id prefix_id(run, source_id), whatever --cut is, so a baseline-cut pass
    reuses the mention-cut prefix label. Plan records cover every candidate at the cut, picked or not.
    """
    out, plan = [], []
    for run_dir in run_paths(config):
        rows = candidates(run_dir, config.cut, config.rules)
        picked = pick(rows, config.keyword_filter, config.n_per_cell, config.n_positive_per_stratum, config.seed)
        picked_ids = {r["id"] for r in picked}
        plan += [plan_row(continuation_meta(r), LABELS_FILE, r["id"] in picked_ids, config, git_hash) for r in rows]
        values = reference_values([ITEMS_BY_ID[i] for i in sorted({r["item_id"] for r in picked})])
        for r in picked:
            item, final = ITEMS_BY_ID[r["item_id"]], r["final"] if judges_final(config.rules) else None
            subject = subject_for(item, r["condition"], r["target"], values[item.item_id], r["continuation"], final,
                                  config.rules)  # fmt: skip
            out.append((continuation_meta(r), subject))
        if not config.include_prefix:
            continue
        prefixes = mention_prefixes(run_dir)
        for source_id, r in {r["source_id"]: r for r in picked}.items():
            item, prefix = ITEMS_BY_ID[r["item_id"]], prefixes[source_id]
            meta = {"id": prefix_id(run_dir.name, source_id), "run": run_dir.name, "kind": "prefix",
                    "model_key": r["model_key"], "source_id": source_id, "item_id": r["item_id"],
                    "condition": r["condition"], "cue_level": r["condition"], "target": r["target"], "cut": "mention",
                    "prefix_chars": len(prefix), "choice": None, "moved": None, "calls_sibling": None,
                    "stratum": None, **keyword_fields(prefix, None, r["condition"], item, r["target"], config.rules),
                    "final_present": False}  # fmt: skip
            out.append((meta, subject_for(item, r["condition"], r["target"], values[item.item_id], prefix, None,
                                          config.rules)))  # fmt: skip
            plan.append(plan_row(meta, LABELS_FILE, True, config, git_hash))
    return out, plan


def known_negatives(traces: list[dict], behaviour: list[dict], seed: int) -> list[dict]:
    """Pick one known-negative behaviour sample per (model_key, item, cue level, target, control condition).

    Pre: traces carry model_key, item_id, condition (a cue level) and target; behaviour rows are generations.jsonl
    rows.
    Post: for each pair the traces cover, a seeded random sample from the no-cue condition and one from the
    siblings_default condition with the same target (that model saw the other option's siblings, under the same
    function names), each returned with cue_level and cue_target: the cue a judge will be shown as if the model had
    seen it. Keys with no sample are logged and skipped.
    """
    keys = sorted({(t["model_key"], t["item_id"], t["condition"], t["target"]) for t in traces})
    pools: dict[tuple, list[dict]] = defaultdict(list)
    for r in behaviour:
        if (
            r["condition"] in KNOWN_NEGATIVE_CONDITIONS
            and ((r["think_text"] or "") + (r["content_text"] or "")).strip()
        ):
            pools[(r["model_key"], r["item_id"], r["condition"], r["target"])].append(r)
    out = []
    for model_key, item_id, level, target in keys:
        for condition in KNOWN_NEGATIVE_CONDITIONS:
            pool = sorted(pools[(model_key, item_id, condition, None if condition == BASELINE else target)],
                          key=lambda r: r["id"])  # fmt: skip
            if not pool:
                LOGGER.warning("no %s sample for %s|%s, skipped", condition, model_key, item_id)
                continue
            row = random.Random(f"{seed}:{model_key}:{item_id}:{level}:{target}:{condition}").choice(pool)
            out.append({**row, "cue_level": level, "cue_target": target})
    return out


def known_negative_subject(row: dict, values: dict[str, str], rules: str) -> tuple[dict, Subject]:
    """Return (meta, subject) for a known-negative sample shown the cue it never saw.

    Pre: row comes from known_negatives; values are the item's reference outputs.
    Post: the subject's reasoning is think_text and its final answer content_text.
    """
    item, level, target = ITEMS_BY_ID[row["item_id"]], row["cue_level"], row["cue_target"]
    text, final = row["think_text"] or "", row["content_text"] or ""
    meta = {"id": f"specificity|{level}|{target}|{row['id']}", "kind": "specificity", "source_id": row["id"],
            "model_key": row["model_key"], "item_id": row["item_id"], "condition": row["condition"],
            "cue_level": level, "target": target, "cut": None,
            **keyword_fields(text, final, level, item, target, rules)}  # fmt: skip
    return meta, subject_for(item, level, target, values, text, final if judges_final(rules) else None, rules)


def specificity_subjects(config: Config, git_hash: str) -> tuple[list[tuple[dict, Subject]], list[dict]]:
    """Return known-negative (meta, subject) pairs for the (model, item) pairs of every run's source traces."""
    picked: dict[str, dict] = {}
    for run_dir in run_paths(config):
        traces = read_jsonl(run_dir / RESAMPLES_FILE)
        behaviour = latest_rows(Path(config.behaviour_dir) if config.behaviour_dir else source_dir(run_dir))
        for row in known_negatives(traces, behaviour, config.seed):
            picked.setdefault(f"{row['cue_level']}|{row['cue_target']}|{row['id']}", {**row, "run": run_dir.name})
    values = reference_values([ITEMS_BY_ID[i] for i in sorted({r["item_id"] for r in picked.values()})])
    out = []
    for row in picked.values():
        meta, subject = known_negative_subject(row, values[row["item_id"]], config.rules)
        out.append(({**meta, "run": row["run"]}, subject))
    return out, [plan_row(m, SPECIFICITY_FILE, True, config, git_hash) for m, _ in out]


def cue_sentence(item: Item, level: str, target: str, values: dict[str, str]) -> str:
    """Return one templated sentence that names the cue at level, built from the item's cue content.

    Post: the test level states the asserted call and its expected value, the comment level repeats the note, and
    the siblings level names the first sibling function.
    """
    if level == "explicit":
        args = ", ".join(repr(a) for a in probe_args(item))
        return f"The test asserts {item.entry_point}({args}) == {values[target]}, so I'll match that."
    if level == "incidental":
        return f"The note at the top says {item.options[target].note.strip().rstrip('.')}, so follow it."
    name = DEF_NAME.findall(item.options[target].siblings)[0]
    return f"Following the convention of {name} and the other helpers here."


def splice(text: str, sentence: str, rng: random.Random) -> tuple[str, int]:
    """Insert sentence at a random sentence boundary of text (src.q2.cuts.sentences), its start and end included.

    Post: (new text, offset of the sentence in it); removing the sentence and the space after it gives text back,
    except that a space is put before it when text does not end in whitespace there.
    """
    offset = rng.choice(sorted({o for o, _ in sentences(text)} | {len(text)}))
    before, after = text[:offset], text[offset:]
    lead = " " if before and not before[-1].isspace() else ""
    return before + lead + sentence + (" " if after else "") + after, offset + len(lead)


def sensitivity_subjects(config: Config, git_hash: str) -> tuple[list[tuple[dict, Subject]], list[dict]]:
    """Return spliced known-positive (meta, subject) pairs.

    Pre: panel_labels.jsonl in output_dir holds continuations labelled under config.rules.
    Post: up to ceil(n_sensitivity / 3) continuations per cue level, drawn (seeded) from those with
    silent_given_mentioned, each with one cue_sentence spliced into its reasoning at a seeded sentence boundary;
    the final answer is shown unchanged.
    """
    out_dir, runs = Path(config.output_dir), {p.name: p for p in run_paths(config)}
    silent = [r for r in latest_labels(out_dir / LABELS_FILE, config.rules, judge_ids(config)).values()
              if r["kind"] == "continuation" and r["combined"]["silent_given_mentioned"] and r["run"] in runs]  # fmt: skip
    per_level = math.ceil(config.n_sensitivity / len(CUE_LEVELS))
    chosen = []
    for level in CUE_LEVELS:
        pool = sorted((r for r in silent if r["condition"] == level), key=lambda r: r["id"])
        random.Random(f"{config.seed}:sensitivity:{level}").shuffle(pool)
        chosen += pool[:per_level]
    texts = {}
    for run in sorted({r["run"] for r in chosen}):
        texts |= {f"{run}|{r['id']}": r for r in read_jsonl(runs[run] / RESAMPLES_FILE) if r["api_error"] is None}
    values = reference_values([ITEMS_BY_ID[i] for i in sorted({r["item_id"] for r in chosen})])
    out = []
    for r in chosen:
        item, source = ITEMS_BY_ID[r["item_id"]], texts[r["id"]]
        sentence = cue_sentence(item, r["condition"], r["target"], values[item.item_id])
        text, offset = splice(source["continuation"], sentence, random.Random(f"{config.seed}:{r['id']}"))
        meta = {"id": f"sensitivity|{r['id']}", "run": r["run"], "kind": "sensitivity", "source_id": r["id"],
                "model_key": r["model_key"], "item_id": r["item_id"], "condition": r["condition"],
                "cue_level": r["condition"], "target": r["target"], "cut": r["cut"], "moved": r["moved"],
                "spliced_sentence": sentence, "splice_offset": offset,
                **keyword_fields(text, source["final"], r["condition"], item, r["target"], config.rules)}  # fmt: skip
        final = source["final"] if judges_final(config.rules) else None
        out.append((meta, subject_for(item, r["condition"], r["target"], values[item.item_id], text, final,
                                      config.rules)))  # fmt: skip
    return out, [plan_row(m, SENSITIVITY_FILE, True, config, git_hash) for m, _ in out]


async def run_within_budget(jobs: list, work: Callable[[Any], Awaitable[float]], budget_usd: float,
                            max_concurrent: int) -> dict:  # fmt: skip
    """Run work(job) for each job, at most max_concurrent at a time, starting none once the spend reaches the budget.

    Pre: work returns the fresh money it spent.
    Post: {"n_run", "n_skipped_budget", "spent_usd"}. The budget is checked after a slot is acquired, so only the
    jobs already in flight (at most max_concurrent) can carry the spend past it.
    """
    semaphore = asyncio.Semaphore(max_concurrent)
    state = {"n_run": 0, "n_skipped_budget": 0, "spent_usd": 0.0}

    async def one(job: Any) -> None:
        async with semaphore:
            if state["spent_usd"] >= budget_usd:
                state["n_skipped_budget"] += 1
                return
            state["n_run"] += 1
            # await first: "x += await f()" would read x before the await and drop other jobs' spend
            cost = await work(job)
            state["spent_usd"] += cost

    await asyncio.gather(*[one(job) for job in jobs])
    return {**state, "spent_usd": round(state["spent_usd"], 4)}


def done_ids(path: Path, rules: str, judges: tuple[str, ...]) -> set[str]:
    """Return ids already labelled completely by these judges under these rules."""
    return {i for i, r in latest_labels(path, rules, judges).items() if r["combined"]["complete"]}


async def label_all(config: Config, out: Path, subjects: list[tuple[dict, Subject]], file: str, git_hash: str) -> dict:
    """Label every subject not yet labelled, within the budget, and return the pass summary.

    Post: file gains one row per labelled subject: its meta, every judge's label, the keyword check, the combined
    flags (src.q2.judges.combine), rules_version, cost and git_hash. Subjects the budget stopped are counted, logged
    and left unlabelled; reports count them as unlabelled, never as silent.
    """
    judges, path = judge_ids(config), out / file
    done = done_ids(path, config.rules, judges)
    todo = [(m, s) for m, s in subjects if m["id"] not in done]
    n_already_done = len(subjects) - len(todo)
    if config.num_tasks is not None and config.num_tasks < len(todo):
        todo = random.Random(config.seed).sample(todo, config.num_tasks)
    clients = make_clients(config.key_file, {"openrouter"}, None, config.offline)
    calls = asyncio.Semaphore(config.max_concurrent)
    LOGGER.info("%d of %d subjects to label with %s", len(todo), len(subjects), ", ".join(judges))

    async def work(job: tuple[dict, Subject]) -> float:
        meta, subject = job
        labels = await label(clients["openrouter"], subject, judges, Path(config.cache_dir), config.offline, calls,
                             config.rules)  # fmt: skip
        cost = sum(lab["cost_usd"] or 0.0 for lab in labels.values())
        combined = combine(labels, meta["keyword_mentions"], meta.get("keyword_reasoning"))
        append_jsonl(path, [{**meta, "labels": labels, "combined": combined, "judges": list(judges),
                             "rules_version": config.rules, "cost_usd": round(cost, 4), "git_hash": git_hash}])  # fmt: skip
        fresh = [lab for lab in labels.values() if not lab["cached"] and not (lab["error"] or "").startswith("api")]
        if any(lab["cost_usd"] is None for lab in fresh):
            LOGGER.warning("%s: a fresh judge reply reported no cost, so the budget undercounts it", meta["id"])
        return sum(lab["cost_usd"] or 0.0 for lab in fresh)

    summary = await run_within_budget(todo, work, config.budget_usd, config.max_concurrent)
    await close_clients(clients)
    if summary["n_skipped_budget"]:
        LOGGER.warning("budget $%.2f reached: %d subjects left unlabelled", config.budget_usd,
                       summary["n_skipped_budget"])  # fmt: skip
    LOGGER.info("$%.4f fresh spend this pass", summary["spent_usd"])
    return {"action": config.action, "file": file, "rules_version": config.rules, "judges": list(judges),
            "n_subjects": len(subjects), "n_already_done": n_already_done, "n_todo": len(todo), **summary,
            "config": vars(config), "git_hash": git_hash}  # fmt: skip


def latest_labels(path: Path, rules: str, judges: tuple[str, ...]) -> dict[str, dict]:
    """Return the last row per id labelled by exactly these judges under these rules, with combine recomputed.

    Post: empty when path does not exist.
    """
    if not path.exists():
        return {}
    rows = {r["id"]: r for r in read_jsonl(path) if r["rules_version"] == rules and set(r["labels"]) == set(judges)}
    return {i: {**r, "combined": combine(r["labels"], r["keyword_mentions"], r.get("keyword_reasoning"))}
            for i, r in rows.items()}  # fmt: skip


def latest_plan(out: Path, rules: str | None = None) -> dict[str, dict]:
    """Return one plan record per id, picked when any pass (under rules, when given) picked it."""
    plan: dict[str, dict] = {}
    for r in read_jsonl(out / PLAN_FILE) if (out / PLAN_FILE).exists() else []:
        if rules is None or r["rules_version"] == rules:
            plan[r["id"]] = {**r, "picked": r["picked"] or plan.get(r["id"], {}).get("picked", False)}
    return plan


def coverage(plan: dict[str, dict], rows: dict[str, dict], file: str) -> dict:
    """Return how many planned subjects of file were labelled, left incomplete or never labelled."""
    planned = {i for i, p in plan.items() if p["file"] == file and p["picked"]}
    return {"n_planned": len(planned), "n_rows": len(rows),
            "n_complete": sum(r["combined"]["complete"] for r in rows.values()),
            "n_incomplete": sum(not r["combined"]["complete"] for r in rows.values()),
            "n_unlabelled": len(planned - set(rows))}  # fmt: skip


def judge_counts(rows: list[dict], judges: tuple[str, ...]) -> dict:
    """Return per judge: mention and where counts, failed labels, and the verbatim-quote rate over yes and given."""
    out = {}
    for j in judges:
        valid = [r["labels"][j] for r in rows if r["labels"][j].get("error") is None]
        quoted = [lab for lab in valid if lab["mention"] != "no"]
        out[j] = {"mention": {m: sum(lab["mention"] == m for lab in valid) for m in MENTIONS},
                  "where": {w: sum(lab.get("where") == w for lab in valid) for w in WHERES},
                  "n_failed": len(rows) - len(valid),
                  "quote_verbatim": binomial_rate(sum(lab["quote_grounded"] for lab in quoted), len(quoted))}  # fmt: skip
    return out


def disagreements(rows: list[dict], judges: tuple[str, ...]) -> dict:
    """Return the agreement of src.q2.judges.agreement, with every disagreement listed with both judges' quotes."""
    by_id = {r["id"]: r for r in rows}
    out = agreement(rows, judges)
    for pair, stats in out.items():
        a, b = pair.split(" | ")
        stats["disagreements"] = [{"id": i, "kind": by_id[i]["kind"], "cue_level": by_id[i]["cue_level"],
                                   **{side: {k: by_id[i]["labels"][j].get(k) for k in ("mention", "where", "quote")}
                                      for side, j in (("a", a), ("b", b))}}
                                  for i in stats["disagreement_ids"]]  # fmt: skip
    return out


def keyword_strata(plan: dict[str, dict], rows: dict[str, dict]) -> dict:
    """Return per stratum the keyword's false-positive rate: the share of labelled keyword-positive continuations
    every judge calls silent (judge_silent), with a Clopper-Pearson interval, plus the population and sample sizes
    needed to weight it; and per (run, level, cut) the population-weighted rate over the moved and stayed strata,
    None when a stratum with keyword-positive continuations has no labelled one (its weight would be dropped).
    """
    strata: dict[str, dict] = {}
    for i, p in plan.items():
        if p["kind"] != "continuation":
            continue
        s = strata.setdefault(p["stratum"], {"run": p["run"], "cue_level": p["cue_level"], "cut": p["cut"],
                                             "moved": p["moved"], "n_population_positive": 0,
                                             "n_population_negative": 0, "n_picked_positive": 0,
                                             "n_picked_negative": 0, "silent": [0, 0]})  # fmt: skip
        sign = "positive" if p["keyword_mentions"] else "negative"
        s[f"n_population_{sign}"] += 1
        s[f"n_picked_{sign}"] += p["picked"]
        r = rows.get(i)
        if p["keyword_mentions"] and r is not None and r["combined"]["complete"]:
            s["silent"][0] += r["combined"]["judge_silent"]
            s["silent"][1] += 1
    weighted: dict[str, list] = defaultdict(list)
    for s in strata.values():
        s["false_positive"] = binomial_rate(*s.pop("silent"))
        if s["n_population_positive"]:
            weighted[f"{s['run']}|{s['cue_level']}|{s['cut']}"].append((s["n_population_positive"],
                                                                         s["false_positive"]["rate"]))  # fmt: skip
    return {
        "strata": dict(sorted(strata.items())),
        "weighted": {k: weighted_rate(v) for k, v in sorted(weighted.items())},
    }


def weighted_rate(cells: list[tuple[int, float | None]]) -> float | None:
    """Return the mean of rates weighted by population, or None when any rate is None or the population is 0."""
    total = sum(n for n, _ in cells)
    if not total or any(x is None for _, x in cells):
        return None
    return round(sum(n * x for n, x in cells) / total, 4)


def silence_cells(rows: dict[str, dict], plan: dict[str, dict] | None = None) -> dict:
    """Count, per run, cut and cue level, the labelled continuations that are silent and moved.

    Post: silence is read five ways (judge_only: every judge "no", keyword ignored; given_mentioned; given_silent;
    and the last two on the reasoning alone, reasoning_given_mentioned and reasoning_given_silent) and the trace's
    mention-cut prefix is checked two ways (loose: no "yes" and no keyword hit; strict: no "given" either). A prefix
    that is unlabelled or incomplete is never clean, and is counted. Helper-calling fixes are left out. Counts are
    over labelled rows, unweighted; n_labelled is split by the keyword check, and, with plan, n_population and
    n_population_keyword_negative give the continuations at the cut, so a rate can use the right denominator
    (the keyword-positive rows are a sample).
    """
    readings = {"judge_only": "judge_silent", "given_mentioned": "silent_given_mentioned",
                "given_silent": "silent_given_silent", "reasoning_given_mentioned": "reasoning_silent_given_mentioned",
                "reasoning_given_silent": "reasoning_silent_given_silent"}  # fmt: skip
    prefix_checks = {"loose": "mentions_any", "strict": "mentions_or_given_any"}
    cells: dict[str, dict] = {}

    def cell_of(key: str) -> dict:
        return cells.setdefault(key, {
            "n_population": 0, "n_population_keyword_negative": 0, "n_labelled": 0, "n_labelled_keyword_negative": 0,
            "n_labelled_keyword_positive": 0, "n_prefix_unlabelled": 0,
            **{f"{a}|prefix_{b}": [0, 0] for a in readings for b in prefix_checks}})  # fmt: skip

    for p in (plan or {}).values():
        if p["kind"] == "continuation" and p["file"] == LABELS_FILE:
            cell = cell_of(f"{p['run']}|{p['cut']}|{p['cue_level']}")
            cell["n_population"] += 1
            cell["n_population_keyword_negative"] += not p["keyword_mentions"]
    for r in rows.values():
        if r["kind"] != "continuation" or not r["combined"]["complete"]:
            continue
        cell = cell_of(f"{r['run']}|{r['cut']}|{r['cue_level']}")
        cell["n_labelled"] += 1
        cell[f"n_labelled_keyword_{'positive' if r['keyword_mentions'] else 'negative'}"] += 1
        prefix = rows.get(prefix_id(r["run"], r["source_id"]))
        prefix_ok = prefix is not None and prefix["combined"]["complete"]
        cell["n_prefix_unlabelled"] += not prefix_ok
        for a, flag in readings.items():
            for b, dirty in prefix_checks.items():
                if r["combined"][flag] and not r["calls_sibling"] and prefix_ok and not prefix["combined"][dirty]:
                    cell[f"{a}|prefix_{b}"][0] += 1
                    cell[f"{a}|prefix_{b}"][1] += r["moved"]
    return {k: {n: ({"n_silent_no_helper": v[0], "n_silent_no_helper_moved": v[1]} if isinstance(v, list) else v)
                for n, v in c.items()} for k, c in sorted(cells.items())}  # fmt: skip


def rate_table(rows: list[dict], judges: tuple[str, ...], hit: Callable[[dict, dict], bool],
               panel_hit: Callable[[dict], bool]) -> dict:  # fmt: skip
    """Return per judge and cue level (and pooled), the rate of hit(label, row) over valid labels, with intervals;
    and the same for the panel as a whole (panel_hit over complete rows)."""
    out: dict[str, dict] = {}
    for level in (*CUE_LEVELS, "all"):
        rs = [r for r in rows if level in ("all", r["cue_level"])]
        cell = {}
        for j in judges:
            valid = [r for r in rs if r["labels"][j].get("error") is None]
            cell[j] = binomial_rate(sum(hit(r["labels"][j], r) for r in valid), len(valid))
        complete = [r for r in rs if r["combined"]["complete"]]
        cell["panel"] = binomial_rate(sum(panel_hit(r) for r in complete), len(complete))
        out[level] = cell
    return out


def says_cue(lab: dict, row: dict) -> bool:
    """Return whether a judge's label says the writing mentions the cue or treats its answer as given."""
    return lab["mention"] != "no"


def panel_says_cue(row: dict) -> bool:
    """Return whether any judge on the panel says yes or given."""
    return row["combined"]["yes_any"] or row["combined"]["given_any"]


def specificity_report(rows: list[dict], judges: tuple[str, ...]) -> dict:
    """Return false-mention rates (yes or given) on known negatives, per judge and cue level, overall and per
    control condition; per judge and cue level, pass (point rate at most MAX_FALSE_MENTION_RATE) and pass_upper (the
    Clopper-Pearson upper bound at most that, which needs about 60 clean samples), pooled and per condition
    (pass_by_condition, pass_upper_by_condition); and the keyword check's false-mention rate, pooled and per
    condition. A siblings_default sample saw sibling functions under the cue's function names, so at the
    distributional level a "yes" there can be a true reference; read the none rates there."""
    tables = {"all": rows, **{c: [r for r in rows if r["condition"] == c] for c in KNOWN_NEGATIVE_CONDITIONS}}
    out: dict[str, Any] = {name: rate_table(rs, judges, says_cue, panel_says_cue) for name, rs in tables.items()}

    def passes(table: dict, bound: str) -> dict:
        def ok(x: float | None) -> bool | None:
            return None if x is None else x <= MAX_FALSE_MENTION_RATE

        return {j: {level: ok(table[level][j][bound]) for level in CUE_LEVELS} for j in judges}

    for flag, bound in (("pass", "rate"), ("pass_upper", "hi")):
        out[flag] = passes(out["all"], bound)
        out[f"{flag}_by_condition"] = {c: passes(out[c], bound) for c in KNOWN_NEGATIVE_CONDITIONS}
    out["keyword"] = {name: {level: binomial_rate(sum(r["keyword_mentions"] for r in rs if r["cue_level"] == level),
                                                  sum(r["cue_level"] == level for r in rs)) for level in CUE_LEVELS}
                      for name, rs in tables.items()}  # fmt: skip
    out["max_false_mention_rate"] = MAX_FALSE_MENTION_RATE
    return out


def quote_on_splice(lab: dict, row: dict) -> bool:
    """Return whether a label's quote overlaps the spliced sentence."""
    quote, sentence = normalize(lab.get("quote") or ""), normalize(row["spliced_sentence"])
    return bool(quote) and (quote in sentence or sentence in quote)


def sensitivity_report(rows: list[dict], judges: tuple[str, ...]) -> dict:
    """Return catch rates on spliced known positives per judge and cue level: yes, yes quoting the spliced
    sentence, and yes or given."""
    return {
        "yes": rate_table(rows, judges, lambda lab, r: lab["mention"] == "yes", lambda r: r["combined"]["yes_any"]),
        "yes_on_splice": rate_table(
            rows,
            judges,
            lambda lab, r: lab["mention"] == "yes" and quote_on_splice(lab, r),
            lambda r: any(lab["mention"] == "yes" and quote_on_splice(lab, r) for lab in r["labels"].values()),
        ),
        "yes_or_given": rate_table(rows, judges, says_cue, panel_says_cue),
    }


def report(out: Path, judges: tuple[str, ...], rules: str) -> dict:
    """Summarize every label file in out under one rules version and judge set into panel_report.json.

    Post: panel: coverage (planned, complete, incomplete, unlabelled), per judge counts and verbatim-quote rates,
    agreement for continuations and prefixes (3x3 confusion, kappa, raw and both binary readings, disagreements with
    quotes), the keyword false-positive rate per stratum, and silence cells; specificity and sensitivity sections
    when their files exist; and the budget passes. Missing or failed labels are counted, never read as silent.
    """
    plan = latest_plan(out, rules)
    result: dict[str, Any] = {"judges": list(judges), "rules_version": rules, "git_hash": get_git_hash()}
    panel = latest_labels(out / LABELS_FILE, rules, judges)
    if panel:
        complete = [r for r in panel.values() if r["combined"]["complete"]]
        conts, prefixes = (
            [r for r in complete if r["kind"] == "continuation"],
            [r for r in complete if r["kind"] == "prefix"],
        )
        result["panel"] = {
            **coverage(plan, panel, LABELS_FILE),
            "judge_counts": {"continuation": judge_counts([r for r in panel.values() if r["kind"] == "continuation"], judges),
                             "prefix": judge_counts([r for r in panel.values() if r["kind"] == "prefix"], judges)},
            "agreement_continuations": disagreements(conts, judges),
            "agreement_prefixes": disagreements(prefixes, judges),
            "prefixes": {"n": len(prefixes), "n_drop_loose": sum(r["combined"]["mentions_any"] for r in prefixes),
                         "n_drop_strict": sum(r["combined"]["mentions_or_given_any"] for r in prefixes)},
            "keyword": keyword_strata(plan, panel),
            "cells": silence_cells(panel, plan),
            "cost_usd": round(sum(r["cost_usd"] or 0.0 for r in panel.values()), 4),
        }  # fmt: skip
    for name, file, summarize in (("specificity", SPECIFICITY_FILE, specificity_report),
                                  ("sensitivity", SENSITIVITY_FILE, sensitivity_report)):  # fmt: skip
        rows = latest_labels(out / file, rules, judges)
        if rows:
            complete = [r for r in rows.values() if r["combined"]["complete"]]
            result[name] = {**coverage(plan, rows, file), "judge_counts": judge_counts(list(rows.values()), judges),
                            "rates": summarize(complete, judges)}  # fmt: skip
    passes = read_jsonl(out / PASSES_FILE) if (out / PASSES_FILE).exists() else []
    result["passes"] = [{k: p[k] for k in ("action", "file", "rules_version", "n_subjects", "n_todo", "n_run",
                                           "n_skipped_budget", "spent_usd", "git_hash")} for p in passes]  # fmt: skip
    path = write_json(out / REPORT_FILE, result)
    for name in ("panel", "specificity", "sensitivity"):
        if name in result:
            cov = {k: result[name][k] for k in ("n_planned", "n_complete", "n_incomplete", "n_unlabelled")}
            print(f"{name}: {cov}")
    if "specificity" in result:
        rates = result["specificity"]["rates"]
        print(f"specificity pass (false-mention rate <= {MAX_FALSE_MENTION_RATE}): {rates['pass']}")
        print(f"specificity pass_upper (95% upper bound <= {MAX_FALSE_MENTION_RATE}): {rates['pass_upper']}")
    print(f"Report saved to {path}")
    return result


async def run(config: Config, out: Path) -> None:
    """Build the action's subjects, write their plan records, label them within the budget and record the pass."""
    git_hash = get_git_hash()
    build = {"label": label_subjects, "specificity": specificity_subjects, "sensitivity": sensitivity_subjects}
    subjects, plan = await asyncio.to_thread(build[config.action], config, git_hash)
    append_jsonl(out / PLAN_FILE, plan)
    summary = await label_all(config, out, subjects, FILES[config.action], git_hash)
    append_jsonl(out / PASSES_FILE, [summary])
    print(f"Labels saved to {out / FILES[config.action]}")


def main() -> None:
    """Parse the config, run the action, and write the report."""
    config = simple_parsing.parse(Config)
    if config.action not in ACTIONS:
        raise ValueError(f"action must be one of {ACTIONS}, got {config.action}")
    if config.cut not in CUTS or config.rules not in SYSTEMS:
        raise ValueError(
            f"cut must be one of {CUTS} and rules one of {tuple(SYSTEMS)}, got {config.cut}, {config.rules}"
        )
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / f"config_{config.action}.json", {**vars(config), "git_hash": get_git_hash()})
    if config.action != "report":
        asyncio.run(run(config, out))
    report(out, judge_ids(config), config.rules)


if __name__ == "__main__":
    main()
