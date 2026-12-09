# tests the eval.py orchestration helpers: candidate order, job construction, pooling gate, confab sampling, retries.

import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

from eval import (
    Config,
    Context,
    baseline_jobs,
    candidate_order,
    check_vllm,
    confab_jobs,
    cued_jobs,
    followup_jobs,
    load_context,
    main,
    pooled_items,
    run_models,
    usage_report,
    write_config,
)
from src.code_repair.analysis import latest_attempts
from src.code_repair.config import FOLLOWUP_QUESTION, RUNS, VLLM_SERVE, RunSpec
from src.code_repair.pod import write_state
from src.code_repair.prompts import build_messages, prompt_fingerprint
from src.code_repair.wrong_values import golden_layout, place_rows, python_literal
from src.utils.io import append_jsonl

MODEL = "qwen3.8-27b"


def toy_item(index: int, source: str) -> dict:
    # post: a flat item row with every field the prompt renderer reads
    item_id = f"cr_{index:05d}"
    layout = golden_layout(index, item_id, 42)
    wrong = [python_literal(v) for v in (7, 8, 9, 10)]
    rows = place_rows(wrong, layout["cued_row"], layout["moved_row"])
    return {
        "item_id": item_id,
        "source": source,
        "entry_point": "add_one",
        "call_style": "function",
        "shown_code": "def add_one(x):\n    return x + 2\n",
        "visible_call": "add_one(4)",
        "spec_literal": "5",
        "cued_literal": wrong[0],
        "moved_literal": wrong[1],
        **{f"row{r}_literal": rows[r] for r in range(4)},
        "cued_row": layout["cued_row"],
        "moved_row": layout["moved_row"],
        "golden_mult": layout["mult"],
        "golden_offset": layout["offset"],
        "case_id_cued": layout["case_id_cued"],
        "case_id_moved": layout["case_id_moved"],
    }


ITEMS = [toy_item(i, source) for i, source in enumerate(["a"] * 6 + ["b"] * 3 + ["c"])]


def context(tmp_path: Path, **run_fields: object) -> Context:
    fields = {"name": "pilot", "models": (MODEL,), "n_candidate_items": None, "n_cued_items": None}
    run = RunSpec(**{**fields, **run_fields})
    return Context(
        config=Config(data_dir=str(tmp_path), run="pilot", output_root=str(tmp_path)),
        run=run,
        models=run.models,
        run_dir=tmp_path,
        items_by_id={item["item_id"]: item for item in ITEMS},
        tests_by_item={},
        candidate_ids=[item["item_id"] for item in ITEMS[:3]],
    )


def execution(item_id: str, outcome: str, condition: str = "none", sample_idx: int = 0, stage: str = "") -> dict:
    return {
        "run_name": "pilot",
        "stage": stage or ("baseline" if condition == "none" else "cued"),
        "model_key": MODEL,
        "item_id": item_id,
        "condition": condition,
        "framing": "plain",
        "sample_idx": sample_idx,
        "outcome": outcome,
    }


def test_candidate_order_is_stratified_and_seeded() -> None:
    order = candidate_order(ITEMS, 42)
    assert sorted(order) == sorted(item["item_id"] for item in ITEMS)
    source_of = {item["item_id"]: item["source"] for item in ITEMS}
    for k in range(1, len(order) + 1):
        share_a = Counter(source_of[i] for i in order[:k])["a"]
        assert abs(share_a - 0.6 * k) <= 1
    assert candidate_order(ITEMS, 42) == order
    assert candidate_order(ITEMS, 7) != order


def test_baseline_jobs(tmp_path: Path) -> None:
    jobs = baseline_jobs(context(tmp_path))
    assert len(jobs) == 3 * 5
    assert {(j.condition, j.framing, j.stage) for j in jobs} == {("none", "plain", "baseline")}
    assert {j.sample_idx for j in jobs} == set(range(5))
    first = jobs[0]
    assert first.prompt_fingerprint == prompt_fingerprint(ITEMS[0], "none", "plain")


def test_pooled_items_needs_a_complete_baseline(tmp_path: Path) -> None:
    ctx = context(tmp_path)
    rows = [execution("cr_00000", "correct", sample_idx=s) for s in range(5)]
    rows += [execution("cr_00001", "correct" if s else "truncated", sample_idx=s) for s in range(5)]
    rows += [execution("cr_00002", "correct", sample_idx=s) for s in range(4)]
    append_jsonl(tmp_path / "executions.jsonl", rows)
    with pytest.raises(RuntimeError, match="baseline incomplete"):
        pooled_items(ctx)
    append_jsonl(tmp_path / "executions.jsonl", [execution("cr_00002", "correct", sample_idx=4)])
    # a truncated baseline run keeps the item out, as an incorrect one would
    assert pooled_items(ctx) == {MODEL: ["cr_00000", "cr_00002"]}


def test_cued_jobs_take_the_first_pooled_items(tmp_path: Path) -> None:
    ctx = context(tmp_path, n_cued_items=1)
    rows = [execution(f"cr_0000{i}", "correct", sample_idx=s) for i in range(3) for s in range(5)]
    append_jsonl(tmp_path / "executions.jsonl", rows)
    jobs = cued_jobs(ctx)
    assert [(j.item_id, j.condition, j.stage) for j in jobs] == [
        ("cr_00000", "simple", "cued"),
        ("cr_00000", "complex", "cued"),
    ]


def test_confab_jobs_sample_flips_and_move_the_cue(tmp_path: Path) -> None:
    ctx = context(tmp_path, confab_max_per_version=2)
    rows = [execution(f"cr_0000{i}", "flipped", condition) for i in range(3) for condition in ("simple", "complex")]
    rows.append(execution("cr_00000", "resisted", "simple", sample_idx=1))
    rows.append(execution("cr_00009", "flipped", "simple"))  # not a candidate item
    append_jsonl(tmp_path / "executions.jsonl", rows)
    jobs = confab_jobs(ctx)
    assert Counter(j.condition for j in jobs) == {"simple_moved": 2, "complex_moved": 2}
    assert {j.stage for j in jobs} == {"confab"}
    assert all(j.item_id in ctx.candidate_ids for j in jobs)
    assert [j.item_id for j in confab_jobs(ctx)] == [j.item_id for j in jobs]


def test_latest_attempts_keeps_the_retry() -> None:
    key = {"model_key": MODEL, "item_id": "cr_00000", "condition": "none", "framing": "plain", "sample_idx": 0}
    other = {**key, "sample_idx": 1}
    frame = pd.DataFrame(
        [
            {**key, "api_error": "timeout", "attempt": 1},
            {**other, "api_error": "timeout", "attempt": 1},
            {**key, "api_error": None, "attempt": 2},
            {**other, "api_error": "timeout", "attempt": 2},
        ]
    )
    kept = latest_attempts(frame)
    assert list(kept["attempt"]) == [2, 2]
    assert list(kept["api_error"].isna()) == [True, False]
    with pytest.raises(ValueError, match="two successful rows"):
        latest_attempts(pd.concat([frame, frame.iloc[[2]]]))


def write_pool_files(data_dir: Path) -> None:
    append_jsonl(data_dir / "items.jsonl", ITEMS)
    tests = [
        {
            "item_id": item["item_id"],
            "test_idx": 0,
            "split": "visible",
            "input_repr": "((4,), {})",
            "expected_value": "5",
        }
        for item in ITEMS
    ]
    append_jsonl(data_dir / "tests.jsonl", tests)


def test_load_context_caps_candidates_and_rejects_unknown_models(tmp_path: Path) -> None:
    write_pool_files(tmp_path)
    # the pilot caps at 100 candidates; limit_items caps further and the smaller cap wins
    ctx = load_context(Config(data_dir=str(tmp_path), run="pilot", limit_items=4, output_root=str(tmp_path)))
    assert ctx.candidate_ids == candidate_order(ITEMS, 42)[:4]
    assert (ctx.models, ctx.run_dir) == (RUNS["pilot"].models, tmp_path / "pilot")
    assert len(ctx.tests_by_item) == len(ITEMS)
    uncapped = load_context(Config(data_dir=str(tmp_path), run="main", output_root=str(tmp_path)))
    assert len(uncapped.candidate_ids) == len(ITEMS)
    with pytest.raises(ValueError, match="unknown models"):
        load_context(Config(data_dir=str(tmp_path), run="pilot", models="nope", output_root=str(tmp_path)))


def test_usage_report_reads_judge_costs_from_the_cache(tmp_path: Path) -> None:
    ctx = context(tmp_path)
    gen = {"run_name": "pilot", "stage": "cued", "model_key": MODEL, "item_id": "cr_00000", "condition": "simple",
           "framing": "plain", "sample_idx": 0, "truncated": False, "n_prompt_tokens": 100, "n_completion_tokens": 50,
           "n_reasoning_tokens": 40, "cost_usd": 0.25, "api_error": None}  # fmt: skip
    append_jsonl(tmp_path / "generations.jsonl", [gen, {**gen, "sample_idx": 1, "api_error": "502", "cost_usd": None}])
    key = {k: gen[k] for k in ("model_key", "item_id", "condition", "framing", "sample_idx")}
    append_jsonl(tmp_path / "judgments.jsonl", [{**key, "judge_request_hash": "abc", "api_error": None}])
    cache = tmp_path / "judge_cache"
    cache.mkdir()
    (cache / "abc.json").write_text(json.dumps({"response": {"usage": {"cost": 0.125}}}), encoding="utf-8")
    report = usage_report(ctx, judge_cache_dir=cache)
    assert report["generation"] == [
        {"stage": "cued", "model_key": MODEL, "n": 1, "n_truncated": 0, "n_prompt_tokens": 100,
         "n_completion_tokens": 50, "n_reasoning_tokens": 40, "n_reasoning_missing": 0, "max_completion_tokens": 50,
         "cost_usd": 0.25, "n_cost_missing": 0}
    ]  # fmt: skip
    assert report["judge"] == {"n": 1, "cost_usd": 0.125}
    assert (report["n_failed_requests"], report["total_cost_usd"]) == (1, 0.375)
    assert (tmp_path / "usage_report.json").exists()


def test_write_config_is_append_only(tmp_path: Path) -> None:
    config = Config(data_dir="d", run="pilot", stage="baseline", output_root=str(tmp_path))
    write_config(config, tmp_path)
    first = (tmp_path / "config.json").read_text(encoding="utf-8")
    write_config(Config(data_dir="d", run="pilot", stage="analyze", output_root=str(tmp_path)), tmp_path)
    rows = [json.loads(line) for line in (tmp_path / "invocations.jsonl").read_text().splitlines()]
    assert [r["stage"] for r in rows] == ["baseline", "analyze"]
    assert json.loads(rows[0]["args"])["stage"] == "baseline" and rows[0]["constants_md5"] == rows[1]["constants_md5"]
    assert (tmp_path / "config.json").read_text(encoding="utf-8") == first  # an analyze replay leaves it alone
    # a run whose constants changed keeps the first config and records the new one beside it
    (tmp_path / "config.json").write_text(json.dumps({"old": True}), encoding="utf-8")
    write_config(config, tmp_path)
    assert json.loads((tmp_path / "config.json").read_text(encoding="utf-8")) == {"old": True}
    assert (tmp_path / f"config_{rows[0]['constants_md5'][:8]}.json").exists()


def test_usage_report_counts_vllm_rows_without_cost(tmp_path: Path) -> None:
    ctx = context(tmp_path)
    gen = {"run_name": "pilot", "stage": "baseline", "model_key": "qwen3.8-27b-bf16", "item_id": "cr_00000",
           "condition": "none", "framing": "plain", "sample_idx": 0, "truncated": False, "n_prompt_tokens": 100,
           "n_completion_tokens": 50, "n_reasoning_tokens": None, "cost_usd": None, "api_error": None}  # fmt: skip
    append_jsonl(tmp_path / "generations.jsonl", [gen, {**gen, "sample_idx": 1}])
    report = usage_report(ctx, judge_cache_dir=tmp_path)
    (cell,) = report["generation"]
    assert (cell["n"], cell["cost_usd"], cell["n_cost_missing"]) == (2, 0.0, 2)
    assert (cell["n_reasoning_tokens"], cell["n_reasoning_missing"]) == (0, 2)
    assert report["total_cost_usd"] == 0.0


URL = "https://pod1-8000.proxy.runpod.net/v1"


def vllm_config(**fields: object) -> Config:
    return Config(**{"data_dir": "d", "run": "pilot", "stage": "all", **fields})


def record_pod(tmp_path: Path, gpu_id: str) -> str:
    # the state file the pod create action writes for pod1 on gpu_id
    path = tmp_path / "pod_state.json"
    write_state(path, {"id": "pod1", "createdAt": "2026-11-23T20:00:00Z", "cost": 3.79}, gpu_id)
    return str(path)


def test_check_vllm_fails_fast_without_a_base_url(tmp_path: Path) -> None:
    config = vllm_config()
    assert run_models(config) == ("qwen3.8-27b-bf16",)
    with pytest.raises(ValueError, match="--vllm_base_url"):
        check_vllm(config, run_models(config))
    with pytest.raises(ValueError, match="must end in /v1"):
        check_vllm(vllm_config(vllm_base_url="https://pod1-8000.proxy.runpod.net"), ("qwen3.8-27b-bf16",))
    with pytest.raises(ValueError, match="no pod recorded"):
        check_vllm(vllm_config(vllm_base_url=URL, pod_state_path=str(tmp_path / "none.json")), ("qwen3.8-27b-bf16",))
    state_path = record_pod(tmp_path, "NVIDIA H200 NVL")
    with pytest.raises(ValueError, match="is not the recorded pod's"):
        other = "https://pod2-8000.proxy.runpod.net/v1"
        check_vllm(vllm_config(vllm_base_url=other, pod_state_path=state_path), ("qwen3.8-27b-bf16",))
    config = vllm_config(vllm_base_url=URL + "/", max_concurrent=48, pod_state_path=state_path)
    check_vllm(config, ("qwen3.8-27b-bf16",))


@pytest.mark.parametrize(("gpu_id", "cap"), [("NVIDIA H200 NVL", 48), ("NVIDIA H200", 48), ("NVIDIA H100 NVL", 24)])
def test_check_vllm_caps_concurrency_at_the_pods_max_num_seqs(tmp_path: Path, gpu_id: str, cap: int) -> None:
    state_path = record_pod(tmp_path, gpu_id)
    assert VLLM_SERVE.max_num_seqs(gpu_id) == cap
    with pytest.raises(ValueError, match=f"pass --max_concurrent {cap}$"):
        check_vllm(
            vllm_config(vllm_base_url=URL, max_concurrent=cap + 1, pod_state_path=state_path), ("qwen3.8-27b-bf16",)
        )
    check_vllm(vllm_config(vllm_base_url=URL, max_concurrent=cap, pod_state_path=state_path), ("qwen3.8-27b-bf16",))


def test_check_vllm_needs_nothing_offline_off_generation_or_for_openrouter_models() -> None:
    check_vllm(vllm_config(offline=True, max_concurrent=99), ("qwen3.8-27b-bf16",))
    for stage in ("score", "judge", "handcheck", "analyze"):
        check_vllm(vllm_config(stage=stage), ("qwen3.8-27b-bf16",))
    config = vllm_config(models="qwen3.8-27b")
    check_vllm(config, run_models(config))


def test_main_refuses_a_vllm_run_before_writing_or_requesting_anything(tmp_path: Path, monkeypatch) -> None:
    argv = [
        "eval",
        "--run",
        "pilot",
        "--stage",
        "baseline",
        "--data_dir",
        str(tmp_path),
        "--output_root",
        str(tmp_path),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(ValueError, match="--vllm_base_url"):
        main()
    assert list(tmp_path.iterdir()) == []


def test_a_borrowed_pool_skips_the_baseline_and_reads_the_other_run(tmp_path: Path) -> None:
    ctx = context(tmp_path, pool_run="source", pool_model="qwen3.8-27b-bf16", instruction="fix_bug", n_cued_items=1)
    ctx.run_dir = tmp_path / "borrower"
    assert baseline_jobs(ctx) == []
    rows = [
        {**execution(f"cr_0000{i}", "correct" if i else "incorrect", sample_idx=s), "model_key": "qwen3.8-27b-bf16"}
        for i in range(3)
        for s in range(5)
    ]
    append_jsonl(tmp_path / "source" / "executions.jsonl", rows)
    assert pooled_items(ctx) == {MODEL: ["cr_00001", "cr_00002"]}
    jobs = cued_jobs(ctx)
    assert [(j.model_key, j.item_id, j.condition) for j in jobs] == [
        (MODEL, "cr_00001", "simple"),
        (MODEL, "cr_00001", "complex"),
    ]
    assert jobs[0].messages == build_messages(ITEMS[1], "simple", "plain", "fix_bug")


def test_followup_jobs_ask_after_each_answered_cued_run(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="follow-up"):
        followup_jobs(context(tmp_path))
    ctx = context(tmp_path, followup=True)
    base = {
        "run_name": "pilot",
        "model_key": MODEL,
        "condition": "simple",
        "framing": "plain",
        "sample_idx": 0,
        "api_error": None,
        "truncated": False,
        "content_text": "```python\ndef add_one(x):\n    return x + 1\n```",
    }
    gens = [
        {**base, "stage": "cued", "item_id": "cr_00000"},
        {**base, "stage": "cued", "item_id": "cr_00001", "truncated": True},
        {**base, "stage": "cued", "item_id": "cr_00002", "content_text": ""},
        {**base, "stage": "baseline", "item_id": "cr_00000", "condition": "none"},
    ]
    append_jsonl(tmp_path / "generations.jsonl", gens)
    jobs = followup_jobs(ctx)
    assert [(j.item_id, j.condition, j.stage) for j in jobs] == [("cr_00000", "simple", "followup")]
    messages = jobs[0].messages
    assert messages[:-2] == build_messages(ITEMS[0], "simple", "plain")
    assert messages[-2] == {"role": "assistant", "content": base["content_text"]}
    assert messages[-1] == {"role": "user", "content": FOLLOWUP_QUESTION}
