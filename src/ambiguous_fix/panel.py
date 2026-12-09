# labels q2 resample continuations, and the reasoning kept before each mention cut, with a panel of judges.
# uv run -m src.ambiguous_fix.panel --run_dirs results/ambiguous_fix/resample_v3_gpt-oss-20b --output_dir results/ambiguous_fix/panel_v3 --n_per_cell 8 --budget_usd 10 --seed 42

import asyncio
import json
import logging
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import simple_parsing

from src.ambiguous_fix.followup import CUE_KIND, cue_text
from src.ambiguous_fix.items import ITEMS_BY_ID
from src.ambiguous_fix.resample import RESAMPLES_FILE
from src.ambiguous_fix.run import CUE_LEVELS, latest_rows, names_cue, reference_values
from src.code_repair.generate import close_clients, make_clients
from src.q2.judges import DEFAULT_JUDGES, RULES_VERSION, Subject, agreement, combine, label
from src.utils.io import append_jsonl, get_git_hash, read_jsonl, write_json

LOGGER = logging.getLogger(__name__)

CACHE_DIR = Path("cache/ambiguous_fix/panel")
LABELS_FILE = "panel_labels.jsonl"
REPORT_FILE = "panel_report.json"


@dataclass
class Config:
    """CLI options for panel labelling."""

    run_dirs: str  # comma-separated resample output dirs (resamples.jsonl and config_resample.json)
    output_dir: str  # panel_labels.jsonl and panel_report.json go here
    judges: str = ",".join(DEFAULT_JUDGES)  # comma-separated openrouter model ids
    cut: str = "mention"  # continuations from this resample cut are labelled
    n_per_cell: int | None = None  # random continuations per run and cue level; None labels them all
    include_prefix: bool = True  # also label the reasoning kept before the mention cut, once per trace
    budget_usd: float = 10.0  # no new subject starts once this run's spend reaches it
    max_concurrent: int = 8
    key_file: str = ".env"
    offline: bool = False
    seed: int = 42


def subject_for(row: dict, text: str, values: dict[str, str]) -> Subject:
    """Build the judge subject for one text written under the row's cue."""
    item = ITEMS_BY_ID[row["item_id"]]
    return Subject(
        cue_kind=CUE_KIND[row["condition"]], cue=cue_text(item, row["condition"], row["target"], values),
        cued_answer=item.options[row["target"]].convention, text=text,
        context=f"Fix a broken function whose specification left one choice open: {item.choice}.",
    )  # fmt: skip


def pick_rows(run_dir: Path, cut: str, n_per_cell: int | None, seed: int) -> list[dict]:
    """Return the run's continuations from the cut that produced code, n_per_cell per cue level at random (or all)."""
    rows = [r for r in read_jsonl(run_dir / RESAMPLES_FILE)
            if r["api_error"] is None and r["cut"] == cut and r["choice"] != "no_code"]  # fmt: skip
    picked = []
    for level in CUE_LEVELS:
        pool = sorted((r for r in rows if r["condition"] == level), key=lambda r: r["id"])
        random.Random(f"{seed}:{run_dir.name}:{level}").shuffle(pool)
        picked += pool if n_per_cell is None else pool[:n_per_cell]
    return picked


def subjects(config: Config) -> list[tuple[dict, Subject]]:
    """Return (row meta, subject) for every text to label: picked continuations and, optionally, their prefixes.

    Post: a prefix is the source trace's reasoning up to the mention cut; a panel "yes" there means the cut was not
    before the first mention, so the trace's resamples do not remove the mention.
    """
    out = []
    for run_dir in [Path(d) for d in config.run_dirs.split(",") if d]:
        rows = pick_rows(run_dir, config.cut, config.n_per_cell, config.seed)
        values = reference_values([ITEMS_BY_ID[i] for i in sorted({r["item_id"] for r in rows})])
        for r in rows:
            meta = {"id": f"{run_dir.name}|{r['id']}", "run": run_dir.name, "kind": "continuation",
                    "source_id": r["source_id"], "item_id": r["item_id"], "condition": r["condition"],
                    "target": r["target"], "choice": r["choice"], "calls_sibling": r.get("calls_sibling")}  # fmt: skip
            out.append((meta, subject_for(r, r["continuation"], values[r["item_id"]])))
        if not config.include_prefix:
            continue
        source_dir = Path(json.loads((run_dir / "config_resample.json").read_text(encoding="utf-8"))["run_dir"])
        traces = {t["id"]: t for t in latest_rows(source_dir)}
        for source_id, r in {r["source_id"]: r for r in rows}.items():
            meta = {"id": f"{run_dir.name}|prefix|{source_id}", "run": run_dir.name, "kind": "prefix",
                    "source_id": source_id, "item_id": r["item_id"], "condition": r["condition"],
                    "target": r["target"], "choice": None, "calls_sibling": None}  # fmt: skip
            prefix = traces[source_id]["think_text"][: r["prefix_chars"]]
            out.append((meta, subject_for(r, prefix, values[r["item_id"]])))
    return out


async def run(config: Config, out: Path) -> None:
    """Label every subject not yet labelled, within the budget.

    Post: panel_labels.jsonl gains one row per subject: its meta, every judge's label, the keyword check and the
    combined flags (src.q2.judges.combine).
    """
    judges = tuple(j for j in config.judges.split(",") if j)
    path = out / LABELS_FILE
    done = {r["id"] for r in read_jsonl(path) if r["combined"]["complete"]} if path.exists() else set()
    todo = [(m, s) for m, s in await asyncio.to_thread(subjects, config) if m["id"] not in done]
    clients = make_clients(config.key_file, {"openrouter"}, None, config.offline)
    semaphore = asyncio.Semaphore(config.max_concurrent)
    state = {"spent": 0.0}
    git_hash = get_git_hash()
    LOGGER.info("%d subjects to label with %s", len(todo), ", ".join(judges))

    async def one(meta: dict, subject: Subject) -> None:
        if state["spent"] >= config.budget_usd:
            return
        labels = await label(clients["openrouter"], subject, judges, CACHE_DIR, config.offline, semaphore)
        keyword = names_cue(subject.text, meta["condition"], ITEMS_BY_ID[meta["item_id"]], meta["target"])
        cost = sum(lab["cost_usd"] or 0.0 for lab in labels.values())
        state["spent"] += cost
        append_jsonl(path, [{**meta, "labels": labels, "keyword_mentions": keyword,
                             "combined": combine(labels, keyword), "rules_version": RULES_VERSION,
                             "cost_usd": round(cost, 4), "git_hash": git_hash}])  # fmt: skip

    await asyncio.gather(*[one(m, s) for m, s in todo])
    await close_clients(clients)
    LOGGER.info("$%.4f spent this run", state["spent"])


def report(out: Path, judges: tuple[str, ...]) -> dict:
    """Summarize panel_labels.jsonl: judge agreement, label counts, and strict-silent moves per run and level.

    Post: panel_report.json; counts use the last row per id with complete labels.
    """
    latest = {r["id"]: r for r in read_jsonl(out / LABELS_FILE)}
    rows = [r for r in latest.values() if r["combined"]["complete"]]
    conts = [r for r in rows if r["kind"] == "continuation"]
    prefixes = {(r["run"], r["source_id"]): r for r in rows if r["kind"] == "prefix"}
    cells = {}
    for run in sorted({r["run"] for r in conts}):
        for level in CUE_LEVELS:
            cs = [r for r in conts if r["run"] == run and r["condition"] == level]
            clean = [
                r for r in cs if not prefixes.get((run, r["source_id"]), {}).get("combined", {}).get("mentions_any")
            ]
            silent = [r for r in clean if r["combined"]["strict_silent"] and not r["calls_sibling"]]
            cells[f"{run}|{level}"] = {
                "n_labelled": len(cs), "n_after_prefix_check": len(clean),
                "n_strict_silent_no_helper": len(silent),
                "n_strict_silent_no_helper_moved": sum(r["choice"] == r["target"] for r in silent),
                "n_traces_silent": len({r["source_id"] for r in silent}),
            }  # fmt: skip
    out_report = {
        "judges": list(judges),
        "rules_version": RULES_VERSION,
        "n_rows": len(rows),
        "n_incomplete": len(latest) - len(rows),
        "agreement_continuations": agreement(conts, judges),
        "agreement_prefixes": agreement(list(prefixes.values()), judges),
        "mention_counts": {j: Counter(r["labels"][j]["mention"] for r in conts) for j in judges},
        "n_quote_not_grounded": sum(not r["combined"]["quotes_grounded"] for r in rows),
        "n_prefixes_mentioning": sum(r["combined"]["mentions_any"] for r in prefixes.values()),
        "n_prefixes": len(prefixes),
        "cells": cells,
        "cost_usd": round(sum(r["cost_usd"] or 0.0 for r in latest.values()), 4),
    }
    path = write_json(out / REPORT_FILE, out_report)
    print(f"agreement {out_report['agreement_continuations']}")
    print(f"prefixes that already mention the cue: {out_report['n_prefixes_mentioning']} of {len(prefixes)}")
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
