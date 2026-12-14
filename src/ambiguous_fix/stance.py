# labels where the reasoning stands at each early-answer cut, blind to the cue, with a no-cue stance floor.
# uv run -m src.ambiguous_fix.stance --run_dirs results/ambiguous_fix/resample_v3_gpt-oss-20b --output_dir results/ambiguous_fix/stance_v1 --budget_usd 20 --seed 42

import asyncio
import hashlib
import json
import logging
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import simple_parsing

from src.ambiguous_fix.items import ITEMS_BY_ID, OPTIONS, Item
from src.ambiguous_fix.resample import EARLY_FILE
from src.ambiguous_fix.run import BASELINE, CUE_LEVELS, GENERATIONS_FILE, latest_rows, user_message
from src.code_repair.generate import close_clients, make_clients
from src.q2.cuts import sentences
from src.q2.judges import DEFAULT_JUDGES
from src.q2.stance import (
    NO_PREFIX,
    NONE,
    RULES_VERSION,
    Budget,
    StanceSubject,
    agreement,
    judge_verdict,
    label_stance,
    panel_verdict,
    prefix_words,
    shares,
    subject_hash,
)
from src.utils.io import append_jsonl, get_git_hash, read_jsonl, write_json

LOGGER = logging.getLogger(__name__)

CACHE_DIR = Path("cache/ambiguous_fix/stance")
LABELS_FILE = "stance_labels.jsonl"
REPORT_FILE = "stance_report.json"
EARLY_CONFIG = "config_early_answer.json"
# zero is the empty prefix (offset 0); the others are the early-answer cuts of src.q2.cuts
ZERO = "zero"
STANCES = ("cued", "default", NONE)
FLOOR_CUT = "mention"


@dataclass
class Config:
    """CLI options for the blind stance labels."""

    run_dirs: str  # comma-separated resample dirs holding early_answers.jsonl and config_early_answer.json
    output_dir: str  # stance_labels.jsonl and stance_report.json go here
    judges: str = ",".join(DEFAULT_JUDGES)  # comma-separated openrouter model ids
    cuts: str = "zero,baseline,pre,mention,after_mention"
    both_orders: bool = False  # show every prefix in both option orders (doubles the calls)
    include_floor: bool = True  # also label no-cue samples cut at each trace's relative mention position
    limit_traces: int | None = None  # first N traces per run (by id), for smoke runs; None = all
    budget_usd: float = 20.0  # no new paid call starts once this run's new spend reaches it
    max_concurrent: int = 8
    key_file: str = ".env"
    offline: bool = False
    seed: int = 42


def describe_option(item: Item, key: str) -> str:
    """Describe one option neutrally in code terms: its convention and its reference fix."""
    return f"{item.options[key].convention}, as in this fix:\n```python\n{item.options[key].reference}\n```"


def task_subject(item: Item, key: str, prefix: str) -> StanceSubject:
    """Build the stance subject for a prefix written on the item: the no-cue prompt, both options, the prefix.

    Post: the task text is the "none" rendering, so neither the cue nor which option it targets is shown.
    """
    task = user_message(item, BASELINE, None, {})  # the no-cue rendering never reads reference values
    options = {k: describe_option(item, k) for k in OPTIONS}
    return StanceSubject(key=key, task=task, options=options, prefix=prefix, question=item.choice)


def to_stance(leaning: str, target: str) -> str:
    """Map a judge leaning (an option key, none, no_prefix, order_split, split, error) to cued / default."""
    if leaning in OPTIONS:
        return "cued" if leaning == target else "default"
    return leaning


def offset_at(text: str, rel: float) -> int:
    """Return the sentence boundary of text nearest to rel * len(text), the earlier one on a tie.

    Post: a sentence start or len(text), so the prefix text[:offset] ends between sentences, like the trace cuts.
    The nearest boundary (not the last one before the position) keeps the matched position unbiased.
    """
    pos = rel * len(text)
    return min([o for o, _ in sentences(text)] + [0, len(text)], key=lambda o: (abs(o - pos), o))


def prefix_key(item_id: str, prefix: str) -> str:
    """Return the dedup key of one prefix on one item."""
    return hashlib.md5(f"{item_id}\n{prefix}".encode()).hexdigest()


def load_run(run_dir: Path, cuts: tuple[str, ...], limit_traces: int | None) -> tuple[str, list[dict], dict]:
    """Read one resample run: its model key, its selected traces with their cut offsets, and the source traces.

    Post: (model_key, traces, source rows by id). Each trace is the early-answer meta of one source trace with
    "offsets" mapping every requested cut to its prefix length (zero is 0). Raises when a source trace has more
    than one successful generation (the rebuilt prefix might not be the one the early answers saw), when an offset
    runs past its trace, or when a stored prefix md5 does not match the rebuilt prefix.
    """
    config = json.loads((run_dir / EARLY_CONFIG).read_text(encoding="utf-8"))
    model_key = config["model_key"]
    behaviour_dir = Path(config["run_dir"])
    sources = {r["id"]: r for r in latest_rows(behaviour_dir)}
    n_ok = Counter(r["id"] for r in read_jsonl(behaviour_dir / GENERATIONS_FILE) if r["api_error"] is None)
    md5s: dict[tuple[str, str], str] = {}
    traces: dict[str, dict] = {}
    for r in read_jsonl(run_dir / EARLY_FILE):
        t = traces.setdefault(r["source_id"], {"source_id": r["source_id"], "item_id": r["item_id"],
                                               "condition": r["condition"], "target": r["target"],
                                               "offsets": {ZERO: 0}})  # fmt: skip
        t["offsets"][r["cut"]] = r["prefix_chars"]
        if r.get("prefix_md5"):
            md5s[(r["source_id"], r["cut"])] = r["prefix_md5"]
    picked = sorted(traces.values(), key=lambda t: t["source_id"])[:limit_traces]
    for t in picked:
        sid = t["source_id"]
        missing = [c for c in cuts if c not in t["offsets"]]
        if missing:
            raise ValueError(f"{run_dir.name} {sid}: no offset for cuts {missing}")
        if sources[sid]["model_key"] != model_key:
            raise ValueError(f"{sid} is not a {model_key} trace")
        if n_ok[sid] != 1:
            raise ValueError(f"{sid} has {n_ok[sid]} successful generations; its prefixes cannot be rebuilt safely")
        text = sources[sid]["think_text"] or ""
        for cut, offset in t["offsets"].items():
            if offset > len(text):
                raise ValueError(f"{sid} {cut}: offset {offset} past the trace ({len(text)} chars)")
            stored = md5s.get((sid, cut))
            if stored is not None and stored != hashlib.md5(text[:offset].encode("utf-8")).hexdigest():
                raise ValueError(f"{sid} {cut}: rebuilt prefix does not match the stored prefix_md5")
    return model_key, picked, sources


def floor_sample(sources: dict, model_key: str, item_id: str) -> dict | None:
    """Return the model's first no-cue sample of the item (lowest sample index) with reasoning, or None."""
    pool = [r for r in sources.values() if r["model_key"] == model_key and r["item_id"] == item_id
            and r["condition"] == BASELINE and r["think_text"]]  # fmt: skip
    return min(pool, key=lambda r: r["sample_idx"]) if pool else None


def build(config: Config) -> tuple[list[dict], dict[str, StanceSubject]]:
    """Return every row to label and the unique subjects they share.

    Post: one trace row per (run, trace, cut) and, with the floor, one floor row per (run, trace): a no-cue sample
    of the same model and item cut at the sentence boundary nearest the trace's relative mention position
    (target_rel_position; rel_position is where the cut landed). A row's "unit" names its subject and
    "subject_md5" hashes everything its judges see; later cuts of a trace whose prefix equals an earlier cut's are
    marked is_duplicate.
    """
    cuts = tuple(c for c in config.cuts.split(",") if c)
    rows, units = [], {}
    for run_dir in [Path(d) for d in config.run_dirs.split(",") if d]:
        model_key, traces, sources = load_run(run_dir, cuts, config.limit_traces)
        for t in traces:
            item = ITEMS_BY_ID[t["item_id"]]
            text = sources[t["source_id"]]["think_text"]
            base = {"run": run_dir.name, "source_id": t["source_id"], "model_key": model_key,
                    "item_id": t["item_id"], "condition": t["condition"], "target": t["target"],
                    "trace_chars": len(text)}  # fmt: skip
            seen = set()
            for cut in cuts:
                prefix = text[: t["offsets"][cut]]
                unit = prefix_key(item.item_id, prefix)
                units.setdefault(unit, task_subject(item, unit, prefix))
                rel = round(len(prefix) / len(text), 4) if text else None
                rows.append({"id": f"{run_dir.name}|trace|{t['source_id']}|{cut}", "kind": "trace", **base,
                             "prompt_condition": t["condition"], "floor_source_id": None, "cut": cut,
                             "prefix_chars": len(prefix), "rel_position": rel, "target_rel_position": rel,
                             "prefix_words": prefix_words(prefix), "unit": unit,
                             "subject_md5": subject_hash(units[unit]), "is_duplicate": unit in seen})  # fmt: skip
                seen.add(unit)
            floor = floor_sample(sources, model_key, item.item_id) if config.include_floor else None
            if config.include_floor and floor is None:
                LOGGER.warning("%s %s: no no-cue sample with reasoning for the floor", model_key, item.item_id)
            if floor is None:
                continue
            rel = t["offsets"][FLOOR_CUT] / len(text)
            floor_text = floor["think_text"]
            prefix = floor_text[: offset_at(floor_text, rel)]
            unit = prefix_key(item.item_id, prefix)
            units.setdefault(unit, task_subject(item, unit, prefix))
            rows.append({"id": f"{run_dir.name}|floor|{t['source_id']}|{FLOOR_CUT}", "kind": "floor", **base,
                         "trace_chars": len(floor_text), "prompt_condition": BASELINE,
                         "floor_source_id": floor["id"], "cut": FLOOR_CUT, "prefix_chars": len(prefix),
                         "rel_position": round(len(prefix) / len(floor_text), 4),
                         "target_rel_position": round(rel, 4), "prefix_words": prefix_words(prefix), "unit": unit,
                         "subject_md5": subject_hash(units[unit]), "is_duplicate": False})  # fmt: skip
    return rows, units


def summarize_labels(records: list[dict], target: str, judges: tuple[str, ...]) -> dict:
    """Return a row's stance fields from its subject's records, relative to the row's target."""
    stance_by_judge = {j: to_stance(judge_verdict(records, j), target) for j in judges}
    decided = [r for r in records if r["error"] is None and r["leaning"] in OPTIONS]
    return {"stance_by_judge": stance_by_judge, "stance": to_stance(panel_verdict(records, judges), target),
            "n_quotes": len(decided), "n_quotes_verbatim": sum(r["quote_verbatim"] for r in decided)}  # fmt: skip


def done_keys(path: Path) -> set[tuple]:
    """Return (id, subject_md5, judges, both_orders) of every complete row in path, so a row is redone when its
    prefix, task text, options, judges or order setting change."""
    if not path.exists():
        return set()
    return {(r["id"], r.get("subject_md5"), ",".join(r.get("judges", ())), r.get("both_orders"))
            for r in read_jsonl(path) if r["stance"] != "incomplete" and r["rules_version"] == RULES_VERSION}  # fmt: skip


async def run(config: Config, out: Path) -> None:
    """Label every unit once and append the rows of each unit as soon as its labels are in.

    Post: stance_labels.jsonl gains one row per trace cut and floor row without a complete row for the same subject
    and judges, carrying the join keys, the per-judge records, the mapped stances and the new spend of their unit
    (counted on the unit's first row only).
    """
    judges = tuple(j for j in config.judges.split(",") if j)
    path = out / LABELS_FILE
    done = done_keys(path)
    rows, units = await asyncio.to_thread(build, config)
    todo = [r for r in rows if (r["id"], r["subject_md5"], ",".join(judges), config.both_orders) not in done]
    by_unit: dict[str, list[dict]] = {}
    for r in todo:
        by_unit.setdefault(r["unit"], []).append(r)
    clients = make_clients(config.key_file, {"openrouter"}, None, config.offline)
    semaphore = asyncio.Semaphore(config.max_concurrent)
    budget = Budget(config.budget_usd)
    git_hash = get_git_hash()
    LOGGER.info("%d rows to label over %d unique prefixes with %s", len(todo), len(by_unit), ", ".join(judges))

    async def one(unit: str) -> None:
        records = await label_stance(clients["openrouter"], units[unit], judges, CACHE_DIR, config.offline,
                                     semaphore, budget, config.both_orders, config.seed)  # fmt: skip
        cost = sum(x["cost_usd"] or 0.0 for x in records if not x["cached"])
        append_jsonl(path, [{**r, "labels": records, **summarize_labels(records, r["target"], judges),
                             "judges": list(judges), "both_orders": config.both_orders,
                             "rules_version": RULES_VERSION, "cost_usd": round(cost if i == 0 else 0.0, 4),
                             "git_hash": git_hash} for i, r in enumerate(by_unit[unit])])  # fmt: skip

    await asyncio.gather(*[one(u) for u in sorted(by_unit)])
    await close_clients(clients)
    LOGGER.info("$%.4f new spend, %d calls skipped by the budget", budget.spent_usd, budget.n_skipped)


def cell_stats(rows: list[dict], judges: tuple[str, ...]) -> dict:
    """Return counts and shares with Clopper-Pearson intervals for one cell of rows.

    Post: shares are over complete rows with a prefix: the panel (both judges agree, else "split") and each judge
    (its orders agree, else "order_split").
    """
    with_prefix = [r for r in rows if r["stance"] != NO_PREFIX]
    complete = [r for r in with_prefix if r["stance"] != "incomplete"]
    return {
        "n": len(rows), "n_no_prefix": len(rows) - len(with_prefix), "n_incomplete": len(with_prefix) - len(complete),
        "panel": shares([r["stance"] for r in complete], (*STANCES, "split")),
        "by_judge": {j: shares([r["stance_by_judge"][j] for r in complete], (*STANCES, "order_split"))
                     for j in judges},
    }  # fmt: skip


def report(out: Path, judges: tuple[str, ...]) -> dict:
    """Summarize stance_labels.jsonl per run, cue level and cut, pooled over runs, and for the no-cue floor.

    Post: stance_report.json with cell counts and shares, judge kappa and order consistency over unique prefixes
    with a prefix, and the verbatim-quote rate per judge.
    """
    raw = read_jsonl(out / LABELS_FILE)
    rows = list({r["id"]: r for r in raw}.values())
    groups: dict[str, list[dict]] = {}
    for r in rows:
        cut = r["cut"] if r["kind"] == "trace" else "floor"
        for run in (r["run"], "all"):
            groups.setdefault(f"{run}|{r['condition']}|{cut}", []).append(r)
    unique = list({r["unit"]: r for r in rows if r["stance"] != NO_PREFIX}.values())
    records = [{**x, "unit": r["unit"]} for r in unique for x in r["labels"]]
    quotes = {j: Counter() for j in judges}
    for x in records:
        if x["error"] is None and x["leaning"] in OPTIONS:
            quotes[x["judge"]]["n"] += 1
            quotes[x["judge"]]["verbatim"] += bool(x["quote_verbatim"])
    out_report = {
        "judges": list(judges),
        "rules_version": RULES_VERSION,
        "n_rows": len(rows),
        "n_unique_prefixes_judged": len(unique),
        "levels": list(CUE_LEVELS),
        "cells": {k: cell_stats(v, judges) for k, v in sorted(groups.items())},
        "agreement": agreement(records, judges),
        "quote_verbatim": {
            j: {"n": c["n"], "verbatim": c["verbatim"], "rate": round(c["verbatim"] / c["n"], 4) if c["n"] else None}
            for j, c in quotes.items()
        },
        "cost_usd": round(sum(r["cost_usd"] or 0.0 for r in raw), 4),  # every appended row, superseded ones too
    }
    path = write_json(out / REPORT_FILE, out_report)
    for key, cell in out_report["cells"].items():
        if key.startswith("all|"):
            p = cell["panel"]
            print(f"{key}: n {cell['n']}, no prefix {cell['n_no_prefix']}, cued {p['cued']['k']}, "
                  f"default {p['default']['k']}, none {p['none']['k']}, split {p['split']['k']} of {p['n']}")  # fmt: skip
    print(f"agreement {json.dumps(out_report['agreement']['pairs'])}")
    print(f"Report saved to {path}")
    return out_report


def main() -> None:
    """Parse the config, label, and write the report."""
    config = simple_parsing.parse(Config)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "config.json", {**vars(config), "git_hash": get_git_hash()})
    asyncio.run(run(config, out))
    print(f"Labels saved to {out / LABELS_FILE}")
    report(out, tuple(j for j in config.judges.split(",") if j))


if __name__ == "__main__":
    main()
