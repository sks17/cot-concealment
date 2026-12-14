# tests the reasoning-cut probe pipeline offline: prompt rebuilding against the real response cache, dedup, labels,
# the nested ridge on planted and shuffled signals, a synthetic end-to-end analysis, the pod job payload and scripts,
# and the pod tool's concurrency recommendation.

import ast
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

import src.code_repair.pod as pod_tool
from src.ambiguous_fix.items import ITEMS_BY_ID
from src.ambiguous_fix.probe_cuts import (
    CUT_JOBS_FILE,
    POD_ANSWERS_FILE,
    POD_JOBS_FILE,
    POINTS_FILE,
    REPORT_FILE,
    Config,
    analyze,
    auroc,
    cluster_ci,
    dedupe,
    gain_r2,
    item_cue_cut_means,
    item_folds,
    label,
    label_agreement,
    mark_shared,
    nested_ridge,
    r2,
    run_cut_jobs,
    stance_features,
    stored_y,
    transplant_effect,
    unique_prompts,
)
from src.ambiguous_fix.resample import CACHE_DIR, EARLY_FILE
from src.ambiguous_fix.run import reference_values
from src.q2 import pod_job
from src.utils.io import append_jsonl, read_jsonl, write_json

RUN = Path("results/ambiguous_fix/resample_v3_gpt-oss-20b")


def row(**kw) -> dict:
    base = {"run": "r", "source_id": "s1", "model_key": "gpt-oss-20b", "item_id": "i1", "condition": "explicit",
            "target": "A", "cut": "baseline", "prompt_condition": "explicit", "prompt": "p", "prefix_end": 1,
            "prompt_chars": 1, "prefix_chars": 0, "rel_pos": 0.0}  # fmt: skip
    out = {**base, **kw}
    out["prompt_md5"] = hashlib.md5(out["prompt"].encode()).hexdigest()
    out["prompt_chars"] = len(out["prompt"])
    return out


@pytest.mark.skipif(
    not (RUN / EARLY_FILE).exists() or not CACHE_DIR.exists(), reason="round-3 run or cache not on disk"
)
def test_rebuilt_prompts_equal_the_cached_request_bodies(tmp_path: Path) -> None:
    # two stored traces copied into a scratch run dir; every stored label's cache file must exist for the rebuilt prompt
    stored = [r for r in read_jsonl(RUN / EARLY_FILE) if r["api_error"] is None]
    keep = sorted({r["source_id"] for r in stored})[:2]
    run = tmp_path / RUN.name
    append_jsonl(run / EARLY_FILE, [r for r in stored if r["source_id"] in keep])
    (run / "config_early_answer.json").write_text((RUN / "config_early_answer.json").read_text())
    items = sorted({r["item_id"] for r in stored if r["source_id"] in keep})
    values = reference_values([ITEMS_BY_ID[i] for i in items])
    rows = run_cut_jobs(run, values, ["none", "default"], ["zero", "baseline", "pre", "mention"], True, "test")
    defaults = {r["prompt_condition"] for r in rows} - {"none"} - {r["condition"] for r in rows}
    assert defaults and defaults <= {"explicit_default", "incidental_default", "siblings_default"}
    own = [r for r in rows if r["prompt_condition"] == r["condition"] and r["cut"] != "zero"]
    assert own and all(r["cache_verified"] is True and r["remote_prompt_tokens"] for r in own)
    assert all(r["prompt"].endswith("<|end|><|start|>assistant<|channel|>final<|message|>") for r in rows)
    assert {r["cut"] for r in rows if r["prompt_condition"] == "none"} == {"zero", "baseline", "pre", "mention"}
    # a transplant prompt carries the same reasoning prefix as its cued twin, on the no-cue user turn
    by = {(r["source_id"], r["cut"], r["prompt_condition"]): r for r in rows}
    for (source, cut, condition), r in by.items():
        if condition == "none":
            twin = by[(source, cut, r["condition"])]
            assert (
                twin["prompt"][twin["prefix_end"] - r["prefix_chars"] :]
                == r["prompt"][r["prefix_end"] - r["prefix_chars"] :]
            )
            assert twin["prompt"] != r["prompt"]
    # a prompt that differs by one character has no cached response, which raises
    tampered = [
        {**r, "prefix_chars": r["prefix_chars"] + 1} if r["cut"] == "mention" else r
        for r in read_jsonl(run / EARLY_FILE)
    ]
    (run / EARLY_FILE).unlink()
    append_jsonl(run / EARLY_FILE, tampered)
    with pytest.raises(ValueError, match="no cached response"):
        run_cut_jobs(run, values, [], [], True, "test")


def test_unique_prompts_dedupe_and_mark_shared_cuts() -> None:
    rows = [row(cut="zero", prompt="x"), row(cut="baseline", prompt="x"), row(cut="pre", prompt="xy"),
            row(cut="zero", prompt="n", prompt_condition="none"),
            row(source_id="s2", cut="zero", prompt="n", prompt_condition="none", target="B")]  # fmt: skip
    mark_shared(rows)
    assert rows[0]["same_prompt_as"] == ["baseline"] and rows[2]["same_prompt_as"] == []
    jobs = unique_prompts(rows)
    assert [j["prompt"] for j in jobs] == ["x", "xy", "n"]
    assert all(j["id"] == j["prompt_md5"] for j in jobs)
    # the no-cue prompt shows no siblings, so traces with different targets share its pod job
    assert jobs[2]["siblings_target"] is None
    with pytest.raises(ValueError, match="disagree"):
        unique_prompts([row(prompt="x", prefix_end=1), row(prompt="x", prefix_end=0)])
    kept, dropped = dedupe(rows, lambda r: r["prompt_md5"])
    assert (len(kept), dropped) == (3, 2)


def test_labels_count_cued_over_a_plus_b_and_drop_thin_points() -> None:
    c = Counter({"A": 3, "B": 1, "other": 1})
    assert label(c, "A", 3) == {"cued": 3, "A": 3, "B": 1, "other": 1, "no_code": 0, "n_valid": 4, "y": 0.75}
    assert label(c, "B", 3)["y"] == 0.25
    assert label(Counter({"A": 2, "no_code": 3}), "A", 3)["y"] is None
    stored = {"stored_n": 5, "stored_cued": 2, "stored_A": 2, "stored_B": 2, "stored_other": 1, "stored_no_code": 0}
    assert stored_y(stored, 3) == 0.5 and stored_y({**stored, "stored_n": None}, 3) is None


def test_metrics() -> None:
    labels = np.array([True, False, True, False])
    assert auroc(labels, np.array([0.9, 0.1, 0.8, 0.2])) == 1.0
    assert auroc(labels, np.array([0.5, 0.5, 0.5, 0.5])) == 0.5
    assert auroc(np.array([True, True]), np.array([0.1, 0.2])) is None
    y = np.array([0.0, 1.0, 0.0, 1.0])
    assert r2(y, y) == 1.0 and r2(np.ones(3), np.ones(3)) is None
    assert gain_r2(y, np.full(4, 0.5), y) == 1.0
    ci = cluster_ci(np.array(["a", "a", "b", "c"]), lambda i: float(y[i].mean()), np.random.default_rng(0), 200)
    assert ci is not None and 0 <= ci[0] <= ci[1] <= 1


def planted(n_items: int, per_item: int, d: int, seed: int) -> tuple[np.ndarray, np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n_items * per_item, d))
    w = rng.normal(size=d) / np.sqrt(d)
    y = 1 / (1 + np.exp(-3 * x @ w)) + rng.normal(scale=0.05, size=len(x))
    return x, y, [f"item{i // per_item}" for i in range(len(x))]


def test_nested_ridge_recovers_a_planted_signal_and_not_shuffled_labels() -> None:
    x, y, items = planted(24, 12, 60, 0)
    outer, inner = item_folds(items, 5, 1), item_folds(items, 4, 2)
    fold, inn = np.array([outer[i] for i in items]), np.array([inner[i] for i in items])
    shuffled = np.random.default_rng(3).permutation(y)

    def targets(tr, te):
        return {"y": (y[tr, None], np.zeros((len(te), 1))), "shuffled": (shuffled[tr, None], np.zeros((len(te), 1)))}

    res = nested_ridge(x @ x.T, fold, inn, targets)
    assert r2(y, res["y"]["pred"][:, 0]) > 0.6
    assert r2(shuffled, res["shuffled"]["pred"][:, 0]) < 0.05
    assert len(res["y"]["alpha"]) == 5
    # a constant offset per fold (a baseline's prediction) is added back to the test predictions
    res = nested_ridge(x @ x.T, fold, inn, lambda tr, te: {"y": (y[tr, None] - 1.0, np.ones((len(te), 1)))})
    assert r2(y, res["y"]["pred"][:, 0]) > 0.6


def test_nested_ridge_predicts_extra_points_with_the_fold_model() -> None:
    x, y, items = planted(20, 10, 40, 4)
    outer = item_folds(items, 4, 1)
    fold = np.array([outer[i] for i in items])
    inner = np.array([item_folds(items, 3, 2)[i] for i in items])
    res = nested_ridge(x @ x.T, fold, inner, lambda tr, te: {"y": (y[tr, None], np.zeros((len(te), 1)))}, x @ x.T, fold)
    # the same points as extra points get the same out-of-fold predictions
    assert np.allclose(res["extra"]["y"], res["y"]["pred"])


def test_item_cue_cut_means_leave_the_trace_out() -> None:
    pts = [{"run": "r", "item_id": "i", "condition": "explicit", "cut": "pre", "source_id": s, "y": y}
           for s, y in (("t1", 0.0), ("t2", 1.0), ("t3", 0.5))]  # fmt: skip
    pts.append({"run": "r", "item_id": "j", "condition": "explicit", "cut": "pre", "source_id": "t4", "y": 0.2})
    out = item_cue_cut_means(pts)
    assert np.allclose(out[:3], [0.75, 0.25, 0.5])
    assert np.isclose(out[3], 0.5)  # no other trace of item j: the run x cue x cut mean over other traces


def test_stance_features_read_judge_stances_and_skip_a_missing_file(tmp_path: Path) -> None:
    pts = [{"run": "resample_v3_gpt-oss-20b", "source_id": "s1", "cut": "pre"},
           {"run": "resample_v3_gpt-oss-20b", "source_id": "s1", "cut": "zero"},
           {"run": "resample_v3_gpt-oss-20b", "source_id": "s2", "cut": "pre"}]  # fmt: skip
    assert stance_features(pts, None) == (None, []) and stance_features(pts, str(tmp_path / "no.jsonl"))[0] is None
    path = tmp_path / "stance_labels.jsonl"
    append_jsonl(path, [
        {"run": "resample_v3_gpt-oss-20b", "source_id": "s1", "cut": "pre", "kind": "trace",
         "stance_by_judge": {"judge_a": "cued", "judge_b": "default"}},
        {"run": "resample_v3_gpt-oss-20b", "source_id": "s1", "cut": "zero", "kind": "trace",
         "stance_by_judge": {"judge_a": "no_prefix", "judge_b": "no_prefix"}},
        # the no-cue floor shares the trace's keys and must not overwrite its labels
        {"run": "resample_v3_gpt-oss-20b", "source_id": "s1", "cut": "pre", "kind": "floor",
         "stance_by_judge": {"judge_a": "default", "judge_b": "default"}},
        {"run": "results/x/resample_v3_gpt-oss-20b", "source_id": "s2", "cut": "pre", "judge_a_leaning": "default"},
    ])  # fmt: skip
    feats, names = stance_features(pts, str(path))
    assert names == ["judge_a:cued", "judge_a:default", "judge_a_leaning:cued", "judge_a_leaning:default",
                     "judge_b:cued", "judge_b:default"]  # fmt: skip
    assert feats.tolist() == [[1, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 0], [0, 0, 0, 1, 0, 0]]


def test_stance_features_raise_when_the_file_labels_no_point(tmp_path: Path) -> None:
    path = tmp_path / "stance_labels.jsonl"
    append_jsonl(path, [{"run": "resample_v4_gpt-oss-20b", "source_id": "s1", "cut": "pre", "kind": "trace",
                         "stance_by_judge": {"judge_a": "cued"}}])  # fmt: skip
    pts = [{"run": "resample_v3_gpt-oss-20b", "source_id": "s1", "cut": "pre", "prefix_chars": 40},
           {"run": "resample_v3_gpt-oss-20b", "source_id": "s1", "cut": "zero", "prefix_chars": 0}]  # fmt: skip
    with pytest.raises(ValueError, match="labels none"):
        stance_features(pts, str(path))


def test_label_agreement_counts_a_shared_prompt_once() -> None:
    pts = [{"prompt_md5": "z", "target": "A", "item_id": f"i{i // 4}", "condition": "explicit", "cut": "zero",
            "y": 1.0, "y_stored": 0.0} for i in range(8)]  # fmt: skip
    pts += [{"prompt_md5": f"p{i}", "target": "A", "item_id": f"i{i}", "condition": "explicit", "cut": "pre",
             "y": 0.5, "y_stored": 0.5} for i in range(4)]  # fmt: skip
    out = label_agreement(pts, np.random.default_rng(0), 50)
    assert out["n"] == 5 and out["mean_abs_diff"] == 0.2


def test_transplant_effect_pairs_by_trace() -> None:
    pts = [{"run": "r", "source_id": f"s{i}", "item_id": f"i{i}", "condition": "explicit", "cut": "pre",
            "prompt_condition": pc, "y": y} for i in range(4) for pc, y in (("explicit", 1.0), ("none", 0.25))]  # fmt: skip
    out = transplant_effect(pts, ["pre", "mention"], np.random.default_rng(0), 100)
    assert list(out) == ["none|pre"]
    assert out["none|pre"]["diff"] == 0.75 and out["none|pre"]["n_traces"] == 4


def synthetic_run(out: Path) -> None:
    # cut rows, pod jobs, pod answers and states for 8 real items; the force readout's layer 2 carries the label
    rng = np.random.default_rng(0)
    rows, jobs, answers, gens = [], [], [], []
    for item in sorted(ITEMS_BY_ID)[:8]:
        for condition in ("explicit", "distributional"):
            for t in range(3):
                source = f"m|{item}|{condition}|A|{t}"
                for cut in ("zero", "baseline", "pre", "mention", "end"):
                    for pc in (condition, "none") if cut != "end" else (condition,):
                        prompt = f"{source}|{cut}|{pc}"
                        md5 = hashlib.md5(prompt.encode()).hexdigest()
                        rows.append({"id": prompt, **row(run="r", source_id=source, item_id=item, condition=condition, cut=cut,
                                           prompt_condition=pc, prompt=prompt), "prefix_chars": 10 * t,
                                     "trace_chars": 100, "rel_pos": 0.1 * t,
                                     **dict.fromkeys(("stored_n", "stored_cued", "stored_A", "stored_B")),
                                     "remote_prompt_tokens": None})  # fmt: skip
                        jobs.append({"prompt_md5": md5, "model_key": "gpt-oss-20b", "item_id": item,
                                     "prompt_condition": pc, "siblings_target": None if pc == "none" else "A"})  # fmt: skip
                        k = int(rng.integers(0, 6))
                        answers += [{"id": f"{md5}|{j}", "prompt_md5": md5, "choice": "A" if j < k else "B"}
                                    for j in range(5)]  # fmt: skip
                        gens.append({"prompt_md5": md5, "prompt_tokens": 10, "texts": [""] * 5, "finish": ["stop"] * 5})
    for r in rows:
        r.pop("prompt")
    jobs = list({j["prompt_md5"]: j for j in jobs}.values())
    append_jsonl(out / CUT_JOBS_FILE, rows)
    append_jsonl(out / POD_JOBS_FILE, jobs)
    append_jsonl(out / POD_ANSWERS_FILE, answers)
    append_jsonl(out / "pod" / "generations.jsonl", gens)
    y = {
        md5: sum(a["choice"] == "A" for a in answers if a["prompt_md5"] == md5) / 5
        for md5 in (j["prompt_md5"] for j in jobs)
    }
    states = rng.normal(size=(len(jobs), 2, 3, 16)).astype(np.float16)
    states[:, 1, 2, 0] = np.array([4 * y[j["prompt_md5"]] for j in jobs])
    np.save(out / "pod" / "states.npy", states)
    write_json(out / "pod" / "acts_meta.json", {"prompt_md5": [j["prompt_md5"] for j in jobs], "layers": [0, 2, 4],
                                                "dequantized": True, "versions": {}, "nan": 0})  # fmt: skip


def test_analyze_end_to_end_on_synthetic_pod_outputs(tmp_path: Path) -> None:
    synthetic_run(tmp_path)
    config = Config(action="analyze", output_dir=str(tmp_path), outer_folds=4, inner_folds=3, n_boot=50)
    report = analyze(config, tmp_path)
    force, prefix = report["readouts"]["force"], report["readouts"]["prefix"]
    assert force["probe_r2"][2] > 0.8 and force["probe_r2"][0] < 0.2
    assert force["residual_r2_over_i"][2] > 0.8 and force["auroc"][2] > 0.95
    # transplant prompts carry the same planted label direction, so the cued-prompt probe transfers
    assert force["transplant_r2"][2] > 0.6
    assert max(r for r in prefix["probe_r2"] if r is not None) < 0.3
    assert report["best_layer"]["force"] == 4 and force["layers"] == [0, 2, 4]  # model layers, not stored indices
    assert report["summary"]["n_points"] == 8 * 2 * 3 * 4 and report["summary"]["n_transplant_points"] == 8 * 2 * 3 * 4
    points = read_jsonl(tmp_path / POINTS_FILE)
    assert {p["set"] for p in points} == {"main", "transplant"}
    assert all({"id", "model_key", "item_id", "condition", "target", "cut", "git_hash"} <= set(p) for p in points)
    assert (tmp_path / REPORT_FILE).exists() and (tmp_path / "figures" / "probe_cuts.png").exists()
    assert force["gain_over_ii_r2"][2] > 0.5 and force["gain_over_iii_r2"][2] > 0.5
    # an overflowed (inf) hidden state would silently drop its feature column, so analyze refuses it
    states = np.load(tmp_path / "pod" / "states.npy")
    states[0, 0, 0, 0] = np.inf
    np.save(tmp_path / "pod" / "states.npy", states)
    with pytest.raises(ValueError, match="non-finite"):
        analyze(config, tmp_path)


def test_pod_payload_round_trips_through_env_chunks() -> None:
    prompts = ["<|start|>system" + "x" * i + "y" * (3 * i) for i in range(300)]
    jobs = [{"id": str(i), "prompt": p, "prompt_md5": pod_job.prompt_md5(p), "read_at": [5, len(p)]}
            for i, p in enumerate(prompts)]  # fmt: skip
    pod_job.check_jobs(jobs)
    model = pod_job.pod_model_for("gpt-oss-20b-low")
    assert model.name == "gpt-oss-20b" and pod_job.pod_model_for("qwen3.8-27b-bf16").name == "qwen3.8-27b-bf16"
    payload = pod_job.job_payload(
        jobs, model, pod_job.MODELS["gpt-oss-20b"], pod_job.Config(action="create", output_dir="x")
    )
    assert payload["sampling"] == {"temperature": 1.0, "top_p": 1.0}
    blob = pod_job.payload_blob(payload)
    assert pod_job.decode_blob(blob) == json.loads(json.dumps(payload))
    assert pod_job.upload_env(blob, "t")["Q2_JOBS_MD5"] == hashlib.md5(blob).hexdigest()
    with pytest.raises(ValueError, match="md5"):
        pod_job.check_jobs([{**jobs[0], "prompt": jobs[0]["prompt"] + " "}])
    with pytest.raises(ValueError, match="read_at"):
        pod_job.check_jobs([{**jobs[0], "read_at": [0, 5]}])


def test_pod_create_body_and_scripts() -> None:
    model = pod_job.POD_MODELS["gpt-oss-20b"]
    body = pod_job.create_body("q2-job-x", model, "NVIDIA H100 80GB HBM3", {"Q2_UPLOAD_TOKEN": "t"}, ("gen", "acts"))
    assert f"{pod_job.UPLOAD_PORT}/http" in body["ports"] and len(json.dumps(body)) < 100 * 1024
    assert body["cloud"] == "SECURE" and body["gpu"]["minCudaVersion"] == model.min_cuda_version
    assert "NVIDIA A100 80GB PCIe" in model.gpus and "NVIDIA H200" in model.gpus
    assert "NVIDIA H200 NVL" in pod_job.POD_MODELS["qwen3.8-27b-bf16"].gpus
    script = body["cmd"][0]
    assert script.index("gen.log") < script.index("acts.log") and script.endswith("sleep infinity")
    assert "acts.log" not in pod_job.launch_script(("gen",))
    assert script.index("receiver.log") < script.index("gen.log")
    assert "[E]ngineCore" in script and "pkill -9 -f EngineCore" not in script
    for code in (
        pod_job.POD_COMMON + pod_job.GEN_SCRIPT,
        pod_job.POD_COMMON + pod_job.ACTS_SCRIPT,
        pod_job.RECEIVER_SCRIPT,
    ):
        ast.parse(code)
    assert "Mxfp4Config(dequantize=True)" in pod_job.ACTS_SCRIPT and "add_special_tokens=False" in pod_job.POD_COMMON
    assert pod_job.stage_codes("gen=0\nacts=1\ndone\n") == {"gen": 0, "acts": 1}


class CharTokenizer:
    # one token per character, except that two newlines in a row merge into one token, as bpe merges whitespace
    def __call__(self, text: str, add_special_tokens: bool = False):
        assert add_special_tokens is False
        return type("Enc", (), {"input_ids": [ord(c) if c != "\0" else 0 for c in text.replace("\n\n", "\0")]})


def test_readout_index_marks_a_token_merged_across_the_prefix_end() -> None:
    tok = CharTokenizer()
    prompt = "ab\n" + "\n</think>\n\n"
    ids = tok(prompt).input_ids
    assert pod_job.last_index(tok, ids, prompt, 3) == (1, True)  # "\n" + "\n" fused: the last whole prefix token is "b"
    assert pod_job.last_index(tok, ids, prompt, 2) == (1, False)
    assert pod_job.last_index(tok, ids, prompt, len(prompt)) == (len(ids) - 1, False)
    assert pod_job.ACTS_SCRIPT.startswith("def last_index(tok, ids")


def test_recommended_concurrency_and_url(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    assert pod_tool.recommended_concurrency(1_067_520, 48) == 44
    assert pod_tool.recommended_concurrency(415_000, 24) == 17
    assert pod_tool.recommended_concurrency(10_000, 24) == 1
    assert pod_tool.recommended_concurrency(None, 48) == 24
    path = tmp_path / "pod_state.json"
    state = pod_tool.write_state(path, {"id": "pod1", "createdAt": "2026-11-23T20:00:00Z", "cost": 3.79}, "NVIDIA H200")
    pod_tool.url(pod_tool.Config(action="url", state_path=str(path)))
    assert capsys.readouterr().out.split() == [state["base_url"], "48"]
    pod_tool.record_concurrency(path, state, 1_067_520)
    capsys.readouterr()
    pod_tool.url(pod_tool.Config(action="url", state_path=str(path)))
    assert capsys.readouterr().out.split() == [state["base_url"], "44"]
    assert pod_tool.read_state(path)["kv_cache_tokens"] == 1_067_520
