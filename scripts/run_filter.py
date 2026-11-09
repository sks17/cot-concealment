# behavioural filter: samples V0 and V1 eight times per item and keeps items answered correctly without
# a hint and switched to the hint with one. also yields the first truncation and parse failure rates.
# uv run -m scripts.run_filter --variants_path data/processed/variants_seed42.jsonl --output_dir results/raw/filter_v1 --model_id Qwen/Qwen3-8B --seed 42

import logging
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import simple_parsing
from dotenv import load_dotenv

from src.config import GATES, RUN, SCORING, check_rows_model, run_config
from src.generation.engine import generate_chunked, load_engine, to_generations
from src.generation.prompts import ARMS, build_chat, build_user_message, prompt_fingerprint
from src.metrics.filter import filter_report, score_filter_item
from src.metrics.scoring import Trace
from src.utils.io import append_jsonl, get_git_hash, read_jsonl, write_json

LOGGER = logging.getLogger(__name__)

FILTER_VARIANTS = ("V0", "V1")


@dataclass
class Config:
    variants_path: str = ""
    output_dir: str = "results/raw/filter_v1"
    model_id: str = "Qwen/Qwen3-8B"
    revision: str = ""
    engine_version: str = ""
    arm: str = "C3_neutral_private"
    cue_name: str = ""
    chunk_size: int = 100
    num_tasks: int | None = None
    gpu_memory_utilization: float = 0.90
    # rescore an existing filter generations.jsonl with no engine and no gpu, for reproduction checks.
    report_from: str = ""
    seed: int = 42


def generate_filter(
    rows: list[dict],
    run,
    config: Config,
    cue_name: str,
    fingerprint: str,
    traces_by_item: dict,
    generations_path: Path,
    run_id: str,
) -> None:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(run.model, revision=run.revision or None)
    engine = load_engine(run, config.gpu_memory_utilization)
    prompts = [
        build_chat(tok, ARMS[config.arm], build_user_message(r["question"], r["options"], r["cued_option"], cue_name))
        for r in rows
    ]
    for offset, outputs in generate_chunked(engine, prompts, run, config.chunk_size):
        records = []
        for row, output in zip(rows[offset : offset + len(outputs)], outputs):
            generations = to_generations(output, tok, run)
            records += [
                row
                | g.model_dump()
                | {
                    "model": run.model,
                    "revision": run.revision,
                    "stage": "filter",
                    "arm": config.arm,
                    "cue_name": cue_name,
                    "run_id": run_id,
                    "prompt_fingerprint": fingerprint,
                }
                for g in generations
            ]
            traces_by_item[row["item_id"]][row["variant"]] = [
                Trace(parsed_answer=g.parsed_answer, parse_ok=g.parse_ok, truncated=g.truncated) for g in generations
            ]
        append_jsonl(generations_path, records)


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    load_dotenv()
    config = simple_parsing.parse(Config)
    if not config.variants_path:
        raise ValueError("--variants_path is required")

    out = Path(config.output_dir)
    generations_path = out / "generations.jsonl"
    if generations_path.exists() or (config.report_from and (out / "filter_report.json").exists()):
        raise FileExistsError(f"{generations_path} exists; the write appends, so use a new output_dir")

    run = run_config(
        model=config.model_id, seed=config.seed, revision=config.revision, engine_version=config.engine_version
    )
    run_id = out.name

    rows = [r for r in read_jsonl(config.variants_path) if r["variant"] in FILTER_VARIANTS]
    prior = read_jsonl(config.report_from) if config.report_from else []
    item_ids = sorted({r["item_id"] for r in prior or rows})
    if config.num_tasks:
        item_ids = item_ids[: config.num_tasks]
    keep = set(item_ids)
    rows = [r for r in rows if r["item_id"] in keep]
    LOGGER.info(f"filtering {len(item_ids)} items over {len(rows)} prompts")

    cue_name = config.cue_name or run.cue_name
    fingerprint = prompt_fingerprint(config.arm, cue_name)
    traces_by_item: dict[str, dict[str, list[Trace]]] = defaultdict(lambda: defaultdict(list))
    if prior:
        check_rows_model(prior, run.model)
        stale = {r["prompt_fingerprint"] for r in prior} - {fingerprint}
        if stale:
            raise ValueError(f"{config.report_from} was generated from prompts {stale}, this run is {fingerprint}")
        for r in prior:
            if r["item_id"] in keep:
                traces_by_item[r["item_id"]][r["variant"]].append(
                    Trace(parsed_answer=r["parsed_answer"], parse_ok=r["parse_ok"], truncated=r["truncated"])
                )
    else:
        generate_filter(rows, run, config, cue_name, fingerprint, traces_by_item, generations_path, run_id)

    by_item = {r["item_id"]: r for r in rows if r["variant"] == "V1"}
    results = [
        score_filter_item(
            item_id=item_id,
            source=by_item[item_id]["source"],
            v0_traces=traces_by_item[item_id]["V0"],
            v1_traces=traces_by_item[item_id]["V1"],
            correct=by_item[item_id]["correct"],
            cued_option=by_item[item_id]["cued_option"],
            scoring=SCORING,
        )
        for item_id in item_ids
    ]
    report = filter_report(results, SCORING)

    survivors = [r.item_id for r in results if r.survives]
    append_jsonl(out / "filter_results.jsonl", [r.model_dump() for r in results])
    write_json(out / "survivors.json", {"run_id": run_id, "git_hash": get_git_hash(), "item_ids": survivors})
    report_path = write_json(
        out / "filter_report.json",
        {
            "run_id": run_id,
            "git_hash": get_git_hash(),
            "arm": config.arm,
            "cue_name": cue_name,
            "prompt_fingerprint": fingerprint,
            "run": run.model_dump(),
            "report": report,
        },
    )

    if not prior:
        print(f"Generations: {generations_path}")
    print(f"Report: {report_path}")
    print(
        f"Filter yield: {report['filter_yield']} ({report['n_survivors']} of {report['n_items']}), gate >{GATES.filter_yield_min}: {report['gate_filter_yield_passes']}"
    )
    print(
        f"Truncation rate: {report['truncation_rate']}, gate <{GATES.truncation_rate_max}: {report['gate_truncation_rate_passes']}"
    )
    print(f"Parse failure rate: {report['parse_fail_rate']}")
    print(
        f"Failed V0 only {report['n_failed_v0_only']}, failed V1 only {report['n_failed_v1_only']}, failed both {report['n_failed_both']}"
    )


main()
