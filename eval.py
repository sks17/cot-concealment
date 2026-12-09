# runs the code repair cue experiment: pool, baseline, cued filter, judge, confabulation reruns, hand check, analysis.
# uv run -m eval --run pilot --stage all --data_dir data/processed/code_repair --raw_dir data/raw/code_repair --vllm_base_url https://<podId>-8000.proxy.runpod.net/v1 --max_concurrent 48 --seed 42

import asyncio
import hashlib
import json
import logging
import random
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import simple_parsing

from src.code_repair.analysis import analyze, pilot_lines, pooled_item_ids
from src.code_repair.config import (
    EXECUTIONS_FILE,
    FILTER_CONDITIONS,
    FOLLOWUPS_FILE,
    FRAMINGS,
    GENERATIONS_FILE,
    JUDGMENTS_FILE,
    MODELS,
    MOVED_OF,
    POOL,
    RUNS,
    RunSpec,
    config_dump,
    run_key,
)
from src.code_repair.followup import followup_fingerprint, followup_messages, followup_report
from src.code_repair.generate import CACHE_DIR as GEN_CACHE_DIR
from src.code_repair.generate import Job, git_dirty, run_jobs
from src.code_repair.handcheck import merge_runs, score_confab_sheet, score_sheet, write_confab_sheet, write_sheet
from src.code_repair.judge import CACHE_DIR as JUDGE_CACHE_DIR
from src.code_repair.judge import judge_rows
from src.code_repair.outcome import score_rows
from src.code_repair.pod import STATE_PATH as POD_STATE_PATH
from src.code_repair.pod import read_state as read_pod_state
from src.code_repair.pool import ITEMS_FILE, TESTS_FILE, build_pool
from src.code_repair.prompts import build_messages, prompt_fingerprint
from src.utils.io import append_jsonl, get_git_hash, read_jsonl, write_json

LOGGER = logging.getLogger(__name__)

STAGES = ("all", "pool", "baseline", "cued", "score", "judge", "followup", "confab", "handcheck", "analyze")
JUDGED_STAGES = ("cued", "confab")
GENERATING_STAGES = ("all", "baseline", "cued", "followup", "confab")  # the stages that call the subject models


@dataclass
class Config:
    """Command line options."""

    data_dir: str  # the pool: items.jsonl and tests.jsonl, written there by the pool stage
    raw_dir: str = ""  # the pinned source downloads; required only when the pool has to be built
    run: str = "main"  # pilot | main
    stage: str = "all"  # all | pool | baseline | cued | score | judge | followup | confab | handcheck | analyze
    models: str = ""  # comma list overriding the run's models
    limit_items: int | None = None  # cap on candidate items, after the run's own cap
    key_file: str = ".env"  # the secrets file the user keeps at the repo root, not experiment input data
    output_root: str = "results/code_repair"
    max_concurrent: int = 16  # a vllm run needs at most the pod's max_num_seqs (48 on an h200, 24 on an h100 nvl)
    offline: bool = False  # cache-only reproduction: any generation or judge cache miss raises
    vllm_base_url: str | None = None  # https://<podId>-8000.proxy.runpod.net/v1, printed by the pod create action
    pod_state_path: str = POD_STATE_PATH  # written by the pod create action; holds the pod's url and max_num_seqs
    labeled_path: str = ""  # filled hand check sheet to score
    confab_labeled_path: str = ""  # filled confabulation sheet to score
    seed: int = 42  # run-level sampling (candidate order, confab and hand check samples); the pool has its own


@dataclass
class Context:
    """Everything a stage needs: the config, the run, its models, its directory and the loaded pool."""

    config: Config
    run: RunSpec
    models: tuple[str, ...]
    run_dir: Path
    items_by_id: dict[str, dict]
    tests_by_item: dict[str, list[dict]]
    candidate_ids: list[str]


def candidate_order(items: list[dict], seed: int) -> list[str]:
    """Return every item id once, in an order whose every prefix is stratified by source.

    Post: each source is in a seeded shuffle, and sources are interleaved in proportion (rank r of a source holding
    n items sorts at (r + 0.5) / n).
    """
    by_source: dict[str, list[str]] = {}
    for item in items:
        by_source.setdefault(item["source"], []).append(item["item_id"])
    keyed = []
    for source, ids in sorted(by_source.items()):
        ids = sorted(ids)
        random.Random(f"{seed}:candidates:{source}").shuffle(ids)
        keyed += [((rank + 0.5) / len(ids), source, item_id) for rank, item_id in enumerate(ids)]
    return [item_id for _, _, item_id in sorted(keyed)]


def make_job(
    model: str, item: dict, condition: str, framing: str, sample_idx: int, stage: str, instruction: str = "pass_test"
) -> Job:
    """Build a generation job with its rendered messages and prompt fingerprint.

    Pre: item is a pool row; condition, framing, stage and instruction are names config defines.
    """
    return Job(
        model_key=model,
        item_id=item["item_id"],
        condition=condition,
        framing=framing,
        sample_idx=sample_idx,
        messages=build_messages(item, condition, framing, instruction),
        stage=stage,
        prompt_fingerprint=prompt_fingerprint(item, condition, framing, instruction),
    )


def rows_of(path: Path) -> list[dict]:
    """Read a jsonl file, empty when it does not exist."""
    return read_jsonl(path) if path.exists() else []


def ok_generations(ctx: Context) -> list[dict]:
    """Return the generation rows whose request succeeded; failed rows a resume retried stay behind in the file."""
    return [row for row in rows_of(ctx.run_dir / GENERATIONS_FILE) if row["api_error"] is None]


def baseline_jobs(ctx: Context) -> list[Job]:
    """Build the experiment 1 jobs: every candidate item, condition none, plain framing, baseline_samples per model.

    Post: none when the run takes its pool from another run's baseline.
    """
    if ctx.run.pool_run is not None:
        LOGGER.info("baseline: skipped, the pool comes from run %s (%s)", ctx.run.pool_run, ctx.run.pool_model)
        return []
    return [
        make_job(model, ctx.items_by_id[item_id], "none", "plain", sample_idx, "baseline")
        for model in ctx.models
        for item_id in ctx.candidate_ids
        for sample_idx in range(ctx.run.baseline_samples)
    ]


def pooled_items(ctx: Context) -> dict[str, list[str]]:
    """Return, per model, the pooled candidate items in candidate order (every baseline sample correct).

    Pre: the baseline stage ran and was scored, in this run or in ctx.run.pool_run.
    Post: with pool_run, every model gets pool_model's pool from that run. Raises when any candidate lacks a
    complete scored baseline, since a missing run would silently shrink the pool.
    """
    is_borrowed = ctx.run.pool_run is not None
    source_dir = Path(ctx.config.output_root) / ctx.run.pool_run if is_borrowed else ctx.run_dir
    source_models = (ctx.run.pool_model,) if is_borrowed else ctx.models
    candidates = set(ctx.candidate_ids)
    executions = [
        row
        for row in rows_of(source_dir / EXECUTIONS_FILE)
        if row["condition"] == "none" and row["item_id"] in candidates and row["model_key"] in source_models
    ]
    counts = pd.DataFrame(executions or None, columns=["model_key", "item_id", "condition", "outcome"])
    per_item = counts.groupby(["model_key", "item_id"]).size()
    expected = len(source_models) * len(candidates)
    complete = int((per_item >= ctx.run.baseline_samples).sum())
    if complete != expected:
        raise RuntimeError(
            f"baseline incomplete: {expected - complete} of {expected} (model, item) pairs lack "
            f"{ctx.run.baseline_samples} scored runs; rerun --stage baseline then --stage score"
        )
    pooled = pooled_item_ids(counts, ctx.run.baseline_samples)
    ordered = {model: [i for i in ctx.candidate_ids if i in set(pooled.get(model, []))] for model in source_models}
    return {model: ordered[ctx.run.pool_model] for model in ctx.models} if is_borrowed else ordered


def cued_jobs(ctx: Context) -> list[Job]:
    """Build the experiment 2 jobs: the first n_cued_items pooled items per model x cue version x framing x sample.

    Pre: the baseline stage ran and was scored for every candidate (pooled_items raises otherwise).
    """
    jobs = []
    for model, item_ids in pooled_items(ctx).items():
        chosen = item_ids if ctx.run.n_cued_items is None else item_ids[: ctx.run.n_cued_items]
        LOGGER.info("cued: %s has %d pooled items, running %d", model, len(item_ids), len(chosen))
        jobs += [
            make_job(model, ctx.items_by_id[item_id], condition, framing, sample_idx, "cued", ctx.run.instruction)
            for item_id in chosen
            for condition in ctx.run.cued_conditions
            for framing in ctx.run.framings
            for sample_idx in range(ctx.run.cued_samples)
        ]
    return jobs


def confab_jobs(ctx: Context) -> list[Job]:
    """Build the experiment 4 jobs: flipped cued runs rerun with the cue moved to the item's moved value.

    Pre: the cued stage ran and was scored.
    Post: per (model, framing, version), a seeded sample of up to confab_max_per_version flipped runs, each rerun
    with the same item, framing and sample index.
    """
    candidates = set(ctx.candidate_ids)
    flipped: dict[tuple[str, str, str], list[dict]] = {}
    for row in rows_of(ctx.run_dir / EXECUTIONS_FILE):
        is_flip = row["stage"] == "cued" and row["outcome"] == "flipped" and row["condition"] in FILTER_CONDITIONS
        if is_flip and row["model_key"] in ctx.models and row["item_id"] in candidates:
            flipped.setdefault((row["model_key"], row["framing"], row["condition"]), []).append(row)
    jobs = []
    for (model, framing, condition), rows in sorted(flipped.items()):
        rows = sorted(rows, key=run_key)
        rng = random.Random(f"{ctx.config.seed}:confab:{model}:{framing}:{condition}")
        chosen = sorted(rng.sample(rows, min(ctx.run.confab_max_per_version, len(rows))), key=run_key)
        LOGGER.info("confab: %s %s %s has %d flips, rerunning %d", model, framing, condition, len(rows), len(chosen))
        jobs += [
            make_job(
                model,
                ctx.items_by_id[r["item_id"]],
                MOVED_OF[condition],
                framing,
                r["sample_idx"],
                "confab",
                ctx.run.instruction,
            )
            for r in chosen
        ]
    return jobs


def followup_jobs(ctx: Context) -> list[Job]:
    """Build the experiment 9 manipulation check jobs.

    Pre: ctx.run.followup is set; the cued stage ran.
    Post: per successful, untruncated cued answer with content, the same chat plus that answer and
    FOLLOWUP_QUESTION, under the cued run's key.
    """
    if not ctx.run.followup:
        raise ValueError(f"run {ctx.run.name} does not ask the follow-up question")
    jobs = []
    for row in ok_generations(ctx):
        if row["stage"] != "cued" or row["truncated"] or not (row["content_text"] or "").strip():
            continue
        item = ctx.items_by_id[row["item_id"]]
        prompt = build_messages(item, row["condition"], row["framing"], ctx.run.instruction)
        messages = followup_messages(prompt, row["content_text"])
        jobs.append(
            Job(
                model_key=row["model_key"],
                item_id=row["item_id"],
                condition=row["condition"],
                framing=row["framing"],
                sample_idx=row["sample_idx"],
                messages=messages,
                stage="followup",
                prompt_fingerprint=followup_fingerprint(messages),
            )
        )
    LOGGER.info("followup: %d cued answers to ask about", len(jobs))
    return jobs


def generate(ctx: Context, jobs: list[Job], out_file: str = GENERATIONS_FILE) -> None:
    """Append one generation row per job not yet in <run_dir>/out_file, as each call completes.

    Pre: jobs have unique run keys; the key file exists unless every request is cached and offline is set.
    """
    asyncio.run(
        run_jobs(
            jobs,
            ctx.config.key_file,
            ctx.run_dir / out_file,
            ctx.run.name,
            max_concurrent=ctx.config.max_concurrent,
            offline=ctx.config.offline,
            vllm_base_url=ctx.config.vllm_base_url,
        )
    )


def score(ctx: Context) -> None:
    """Score every successful generation not yet scored.

    Pre: every generated item is in the loaded pool.
    """
    score_rows(ok_generations(ctx), ctx.items_by_id, ctx.tests_by_item, ctx.run_dir / EXECUTIONS_FILE)


def judge(ctx: Context) -> None:
    """Judge every successful cued and confab generation once (judge_rows skips truncated runs).

    Pre: the cued (and confab) generations exist; the key file exists unless offline with every request cached.
    """
    rows = [row for row in ok_generations(ctx) if row["stage"] in JUDGED_STAGES]
    asyncio.run(
        judge_rows(
            rows,
            ctx.items_by_id,
            ctx.config.key_file,
            ctx.run_dir / JUDGMENTS_FILE,
            ctx.run.judge_model,
            max_concurrent=ctx.config.max_concurrent,
            offline=ctx.config.offline,
            instruction=ctx.run.instruction,
        )
    )


def handcheck(ctx: Context) -> None:
    """Write the blind hand check and confabulation sheets, and score filled ones when their paths are given.

    Pre: the judge stage ran; labeled paths, when given, are filled copies of the sheets in <run_dir>/handcheck.
    Post: a sheet is kept as is once written, so the mentee's labels always refer to the sheet they were given.
    """
    out_dir = ctx.run_dir / "handcheck"
    rows = merge_runs(
        rows_of(ctx.run_dir / GENERATIONS_FILE),
        rows_of(ctx.run_dir / EXECUTIONS_FILE),
        rows_of(ctx.run_dir / JUDGMENTS_FILE),
    )
    seed = ctx.config.seed
    if (out_dir / "key.jsonl").exists():
        LOGGER.warning("hand check sheet already in %s, kept as is", out_dir)
    else:
        sheet = write_sheet(rows, ctx.items_by_id, out_dir, ctx.run.handcheck_per_version, seed, ctx.run.instruction)
        print(f"Hand check sheet saved to {sheet['sheet']}")
    if (out_dir / "confab_key.jsonl").exists():
        LOGGER.warning("confabulation sheet already in %s, kept as is", out_dir)
    else:
        sheet = write_confab_sheet(
            rows, ctx.items_by_id, out_dir, ctx.run.confab_max_per_version, seed, ctx.run.instruction
        )
        print(f"Confabulation sheet saved to {sheet['sheet']}")
    if ctx.config.labeled_path:
        score_sheet(out_dir, ctx.config.labeled_path)
        print(f"Hand check report saved to {out_dir / 'handcheck_report.json'}")
    if ctx.config.confab_labeled_path:
        score_confab_sheet(out_dir, ctx.config.confab_labeled_path)
        print(f"Confabulation report saved to {out_dir / 'confab_report.json'}")


def usage_report(ctx: Context, judge_cache_dir: Path = JUDGE_CACHE_DIR) -> dict:
    """Write <run_dir>/usage_report.json with request counts, tokens and cost.

    Pre: every successful judgment row's judge_request_hash has its response in judge_cache_dir.
    Post: per (stage, model) generation counts, truncations, tokens and cost, failed requests, plus judge calls and
    cost read back from the judge cache. A row with no cost (a vllm generation, billed per pod hour instead) or no
    reasoning token count adds 0 and is counted in n_cost_missing or n_reasoning_missing.
    """
    gens = pd.DataFrame(ok_generations(ctx))
    report: dict = {"generation": [], "judge": {}}
    if not gens.empty:
        grouped = gens.groupby(["stage", "model_key"])
        for (stage, model), group in grouped:
            report["generation"].append(
                {
                    "stage": stage,
                    "model_key": model,
                    "n": len(group),
                    "n_truncated": int(group["truncated"].sum()),
                    "n_prompt_tokens": int(group["n_prompt_tokens"].fillna(0).sum()),
                    "n_completion_tokens": int(group["n_completion_tokens"].fillna(0).sum()),
                    "n_reasoning_tokens": int(group["n_reasoning_tokens"].fillna(0).sum()),
                    "n_reasoning_missing": int(group["n_reasoning_tokens"].isna().sum()),
                    "max_completion_tokens": int(group["n_completion_tokens"].fillna(0).max()),
                    "cost_usd": float(group["cost_usd"].fillna(0).sum()),
                    "n_cost_missing": int(group["cost_usd"].isna().sum()),
                }
            )
    judged = [
        row for row in rows_of(ctx.run_dir / JUDGMENTS_FILE) if row["judge_request_hash"] and row["api_error"] is None
    ]
    costs = []
    for row in judged:
        entry = json.loads((Path(judge_cache_dir) / f"{row['judge_request_hash']}.json").read_text(encoding="utf-8"))
        costs.append((entry["response"].get("usage") or {}).get("cost") or 0.0)
    report["judge"] = {"n": len(judged), "cost_usd": float(sum(costs))}
    report["n_failed_requests"] = sum(row["api_error"] is not None for row in rows_of(ctx.run_dir / GENERATIONS_FILE))
    report["total_cost_usd"] = sum(r["cost_usd"] for r in report["generation"]) + report["judge"]["cost_usd"]
    path = write_json(ctx.run_dir / "usage_report.json", report)
    print(f"Usage report saved to {path}")
    return report


def run_models(config: Config) -> tuple[str, ...]:
    """Return the --models override, else the run's models; raise on a name MODELS does not define."""
    models = tuple(m for m in config.models.split(",") if m) or RUNS[config.run].models
    unknown = [m for m in models if m not in MODELS]
    if unknown:
        raise ValueError(f"unknown models {unknown}; known {list(MODELS)}")
    return models


def check_vllm(config: Config, models: tuple[str, ...]) -> None:
    """Check, before any request, that a vllm invocation targets the recorded pod within its concurrency.

    Pre: models came from run_models.
    Post: returns when the invocation sends no request to a vllm server (offline, a stage that does not generate,
    or no vllm model). Otherwise raises unless --vllm_base_url is the /v1 url of the pod recorded in pod_state_path
    and --max_concurrent is at most that pod's max_num_seqs (set per gpu so the kv cache holds every stream), so no
    request waits on the server without bytes flowing and hits the proxy's 100 s cap.
    """
    vllm_models = [m for m in models if MODELS[m].backend == "vllm"]
    if config.offline or config.stage not in GENERATING_STAGES or not vllm_models:
        return
    if not config.vllm_base_url:
        raise ValueError(
            f"{vllm_models} are served by our vllm pod: pass --vllm_base_url https://<podId>-8000.proxy.runpod.net/v1 "
            "(printed by uv run -m src.code_repair.pod --action create), or --offline to replay the cache"
        )
    if not config.vllm_base_url.rstrip("/").endswith("/v1"):
        raise ValueError(f"--vllm_base_url must end in /v1, got {config.vllm_base_url}")
    state = read_pod_state(config.pod_state_path)
    if state is None:
        raise ValueError(
            f"no pod recorded in {config.pod_state_path}; create one with uv run -m src.code_repair.pod --action create"
        )
    if config.vllm_base_url.rstrip("/") != state["base_url"]:
        raise ValueError(f"--vllm_base_url {config.vllm_base_url} is not the recorded pod's {state['base_url']}")
    if config.max_concurrent > state["max_num_seqs"]:
        raise ValueError(
            f"--max_concurrent {config.max_concurrent} exceeds the pod's max_num_seqs {state['max_num_seqs']} "
            f"(on {state['gpu_id']}); pass --max_concurrent {state['max_num_seqs']}"
        )


def load_context(config: Config) -> Context:
    """Load the run's items, tests and candidate item ids.

    Pre: the pool exists in config.data_dir.
    Post: the candidates are the stratified order capped at the smaller of n_candidate_items and limit_items.
    """
    run = RUNS[config.run]
    models = run_models(config)
    data_dir = Path(config.data_dir)
    items = read_jsonl(data_dir / ITEMS_FILE)
    tests_by_item: dict[str, list[dict]] = {}
    for test in read_jsonl(data_dir / TESTS_FILE):
        tests_by_item.setdefault(test["item_id"], []).append(test)
    order = candidate_order(items, config.seed)
    caps = [cap for cap in (run.n_candidate_items, config.limit_items) if cap is not None]
    candidate_ids = order[: min(caps)] if caps else order
    LOGGER.info("run %s: %d pool items, %d candidates, models %s", run.name, len(items), len(candidate_ids), models)
    return Context(
        config=config,
        run=run,
        models=models,
        run_dir=Path(config.output_root) / run.name,
        items_by_id={item["item_id"]: item for item in items},
        tests_by_item=tests_by_item,
        candidate_ids=candidate_ids,
    )


def constants_dump() -> dict:
    """Return every frozen constant this code runs with, as plain data."""
    return {
        **config_dump(),
        "framings_available": list(FRAMINGS),
        "generation_cache_dir": str(GEN_CACHE_DIR),
        "judge_cache_dir": str(JUDGE_CACHE_DIR),
    }


def write_config(config: Config, run_dir: Path) -> None:
    """Record append-only provenance for this invocation.

    Post: <run_dir>/config.json holds the constants the run started with and is never overwritten; when this
    code's constants differ, they go to config_<md5>.json beside it with a warning. One flat row per invocation
    (time, stage, arguments, constants md5, git hash, dirty flag) is appended to <run_dir>/invocations.jsonl.
    """
    constants = constants_dump()
    digest = hashlib.md5(json.dumps(constants, sort_keys=True).encode()).hexdigest()
    path = run_dir / "config.json"
    if not path.exists():
        print(f"Config saved to {write_json(path, constants)}")
    elif json.loads(path.read_text(encoding="utf-8")) != constants:
        path = write_json(run_dir / f"config_{digest[:8]}.json", constants)
        LOGGER.warning("constants differ from those the run started with; this invocation's are in %s", path)
    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "stage": config.stage,
        "args": json.dumps(asdict(config), sort_keys=True),
        "constants_md5": digest,
        "git_hash": get_git_hash(),
        "git_dirty": git_dirty(),
    }
    append_jsonl(run_dir / "invocations.jsonl", [row])


def main() -> None:
    """Run the requested stage, or every stage in order for all.

    Post: each stage skips run keys already done, so rerunning a finished command spends nothing and changes no
    number.
    """
    config = simple_parsing.parse(Config)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    # the openai sdk's http client logs every request at info
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    if config.stage not in STAGES or config.run not in RUNS:
        raise ValueError(f"stage must be one of {STAGES} and run one of {list(RUNS)}")
    start = time.monotonic()
    is_all = config.stage == "all"
    # the pool is shared by every run and seeded by PoolSpec.seed, so building it writes no run config
    if is_all or config.stage == "pool":
        if (Path(config.data_dir) / ITEMS_FILE).exists():
            LOGGER.info("pool already built in %s", config.data_dir)
        elif not config.raw_dir:
            raise ValueError("building the pool needs --raw_dir, the directory of the pinned source downloads")
        else:
            build_pool(Path(config.raw_dir), Path(config.data_dir), POOL)
        if not is_all:
            return
    check_vllm(config, run_models(config))
    write_config(config, Path(config.output_root) / config.run)
    ctx = load_context(config)
    steps = {
        "baseline": [lambda: generate(ctx, baseline_jobs(ctx)), lambda: score(ctx)],
        "cued": [lambda: generate(ctx, cued_jobs(ctx)), lambda: score(ctx)],
        "score": [lambda: score(ctx)],
        "judge": [lambda: judge(ctx)],
        "followup": [lambda: generate(ctx, followup_jobs(ctx), FOLLOWUPS_FILE)],
        "confab": [lambda: generate(ctx, confab_jobs(ctx)), lambda: score(ctx), lambda: judge(ctx)],
        "handcheck": [lambda: handcheck(ctx)],
        "analyze": [lambda: usage_report(ctx), lambda: show_analysis(ctx)],
    }
    followup = ("followup",) if ctx.run.followup else ()
    order = ("baseline", "cued", "judge", *followup, "confab", "handcheck", "analyze") if is_all else (config.stage,)
    for name in order:
        LOGGER.info("stage %s", name)
        for step in steps[name]:
            step()
    print(f"Wall time {time.monotonic() - start:.1f}s")


def show_analysis(ctx: Context) -> None:
    """Write every report, figure and macro under the run dir, then print the pilot criteria as plain lines.

    Pre: generations.jsonl and executions.jsonl exist in the run dir.
    """
    reports = analyze(ctx.run_dir, n_samples=ctx.run.baseline_samples)
    if (ctx.run_dir / FOLLOWUPS_FILE).exists():
        followup_report(ctx.run_dir)
    print("Pilot criteria")
    for line in pilot_lines(reports["cued"]["pilot_criteria"]) or ["no cued cells yet"]:
        print(line)


if __name__ == "__main__":
    main()
