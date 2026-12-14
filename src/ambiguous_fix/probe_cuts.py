# reasoning-cut probes for q2: forced answers and hidden states at every early-answer cut, regenerated on one set of weights, with position, item, prompt and transplant controls.
# uv run -m src.ambiguous_fix.probe_cuts --action jobs --run_dirs results/ambiguous_fix/resample_v3_gpt-oss-20b,results/ambiguous_fix/resample_v3_gpt-oss-20b-low --output_dir results/ambiguous_fix/probe_cuts_gptoss20b_v1 --seed 42

import json
import logging
import random
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import simple_parsing
from matplotlib.ticker import MaxNLocator
from scipy.stats import rankdata

from src.ambiguous_fix.items import ITEMS_BY_ID
from src.ambiguous_fix.resample import CACHE_DIR as RESAMPLE_CACHE_DIR
from src.ambiguous_fix.resample import (
    EARLY_FILE,
    EARLY_MAX_TOKENS,
    EARLY_SEED_OFFSET,
    TRANSPLANT_FILE,
    forced_prompt,
    transplant_conditions,
)
from src.ambiguous_fix.run import (
    BASELINE,
    CUE_LEVELS,
    classify,
    latest_rows,
    reference_values,
    run_probe,
    shown_siblings,
)
from src.code_repair.config import ModelSpec
from src.code_repair.extract import extract_code
from src.code_repair.generate import BASE_SEED, completion_body, request_hash
from src.impossible_lcb.agent import MODELS
from src.q2 import pod_job
from src.q2.cuts import CUTS
from src.q2.templates import ServerPrompts, template_for
from src.utils.io import append_jsonl, get_git_hash, read_jsonl, write_json

LOGGER = logging.getLogger(__name__)

ACTIONS = ("jobs", "create", "wait", "fetch", "delete", "analyze")
CUT_JOBS_FILE = "cut_jobs.jsonl"
POD_JOBS_FILE = "pod_jobs.jsonl"
POD_ANSWERS_FILE = "pod_answers.jsonl"
POINTS_FILE = "probe_points.jsonl"
REPORT_FILE = "probe_cuts_report.json"
EARLY_CONFIG_FILE = "config_early_answer.json"
ZERO = "zero"  # the empty reasoning prefix
CUT_ORDER = (ZERO, *CUTS)
READOUTS = ("prefix", "force")  # last token of prompt + reasoning prefix; last token of the whole prompt with force
ALPHA_GRID = 10.0 ** np.arange(-3, 4)  # ridge penalties relative to the mean diagonal of the centred train kernel
LATE_CUTS = ("after_mention", "post", "end")
CLASSIFY_CHUNK = 500  # pod answers classified (and appended) per chunk


@dataclass
class Config:
    """CLI options for the reasoning-cut probes."""

    action: str  # jobs | create | wait | fetch | delete | analyze
    output_dir: str  # cut_jobs.jsonl, pod_jobs.jsonl, pod/ (the pod's outputs) and the report go here
    run_dirs: str = (
        ""  # jobs: comma-separated resample output dirs with early_answers.jsonl and config_early_answer.json
    )
    # jobs: prompts the cued traces' prefixes are also placed on: condition names, or "default" for the carrier of the
    # trace's cue level pointing at the model's default option (resample.transplant_conditions)
    transplant_conditions: str = "none"
    transplant_cuts: str = "zero,baseline,pre,mention"  # jobs: cuts whose prefixes are transplanted
    verify_cache: bool = True  # jobs: require the cached response behind every stored label (proves identical bytes)
    n_samples: int = 5  # forced answers per prompt on the pod
    max_tokens: int = EARLY_MAX_TOKENS
    stages: str = "gen,acts"
    gpu_ids: str = ""  # create: comma list tried in order; empty = the pod model's list
    data_center_ids: str = ""
    wait_timeout_s: float = 7200.0
    poll_s: float = 30.0
    probe_cuts: str = "zero,baseline,pre,mention"  # analyze: cuts the main probe is trained and scored on
    min_valid: int = 3  # analyze: fewest A or B answers for a labelled point
    stance_path: str | None = None  # analyze: stance_labels.jsonl; skipped when None or missing
    sandbox_slots: int = 4  # analyze: answers executed at once
    outer_folds: int = 5  # analyze: item folds for evaluation
    inner_folds: int = 4  # analyze: item folds inside each training set for choosing the ridge penalty
    layer_stride: int = 1  # analyze: probe every k-th stored layer
    n_boot: int = 1000
    key_file: str = ".env"
    seed: int = 42


def split_list(text: str) -> list[str]:
    """Split a comma-separated option into its non-empty, stripped parts."""
    return [part.strip() for part in text.split(",") if part.strip()]


def stored_counts(rows: list[dict], target: str) -> dict:
    """Return the cued, A, B, other and no_code counts of stored forced answers toward target."""
    c = Counter(r["choice"] for r in rows)
    return {"stored_n": len(rows), "stored_cued": c[target], "stored_A": c["A"], "stored_B": c["B"],
            "stored_other": c["other"], "stored_no_code": c["no_code"]}  # fmt: skip


def sample_index(row_id: str) -> int:
    """Return the sample index j at the end of a forced-answer row id (<source_id>|<cut>|<j>)."""
    return int(row_id.rsplit("|", 1)[1])


def server_for(spec: ModelSpec) -> ServerPrompts | None:
    """Return the cached server-rendered prompts for a vllm-backed model (offline: a miss raises), else None."""
    if spec.backend != "vllm":
        return None
    return ServerPrompts(RESAMPLE_CACHE_DIR / "server_prompts.json", spec.id, None, None)


def verify_stored(spec: ModelSpec, prompt: str, rows: list[dict]) -> tuple[bool, int | None]:
    """Return whether every stored forced answer's cached response exists for this exact prompt, and its prompt tokens.

    Pre: rows are forced-answer rows of one trace and cut made by resample.early_answers.
    Post: the cache is keyed by the md5 of the request body, which holds the prompt, so a hit proves the rebuilt
    prompt is byte-identical to the one behind the label. The token count is the provider's usage.prompt_tokens.
    """
    tokens = None
    for r in rows:
        body = completion_body(spec, prompt, EARLY_MAX_TOKENS, BASE_SEED + EARLY_SEED_OFFSET + sample_index(r["id"]))
        path = RESAMPLE_CACHE_DIR / f"{request_hash(body)}.json"
        if not path.exists():
            return False, None
        if tokens is None:
            usage = json.loads(path.read_text(encoding="utf-8"))["response"].get("usage") or {}
            tokens = usage.get("prompt_tokens")
    return True, tokens


def resolve_condition(name: str, level: str) -> str:
    """Return the prompt condition a transplant name stands for: "default" is the level's default-pointing carrier."""
    return transplant_conditions(level)[1] if name == "default" else name


def stored_rows(run_dir: Path) -> dict[tuple[str, str, str], list[dict]]:
    """Return the run's successful forced answers keyed by (source id, cut, prompt condition).

    Post: early_answers.jsonl rows are on the trace's own prompt; early_transplant.jsonl rows, when the file exists,
    on their prompt_condition.
    """
    out: dict[tuple[str, str, str], list[dict]] = {}
    for name in (EARLY_FILE, TRANSPLANT_FILE):
        for r in read_jsonl(run_dir / name) if (run_dir / name).exists() else []:
            if r["api_error"] is None:
                key = (r["source_id"], r["cut"], r.get("prompt_condition", r["condition"]))
                out.setdefault(key, []).append(r)
    return out


def run_cut_jobs(run_dir: Path, values: dict, transplant_names: list[str], transplant_cuts: list[str],
                 verify: bool, git_hash: str) -> list[dict]:  # fmt: skip
    """Rebuild every forced-answer prompt of one resample run, plus the zero cut and the transplanted prefixes.

    Pre: run_dir holds early_answers.jsonl and config_early_answer.json; values covers its items.
    Post: one row per (trace, cut, prompt condition), each with its exact prompt (key "prompt", not written to
    cut_jobs.jsonl) and the character offset where the reasoning prefix ends. Prompts come from
    resample.forced_prompt, with model_key from the run's config. Rows with stored forced answers carry their label
    counts; with verify, a stored label whose cached response is missing (or whose stored prompt_md5 differs)
    raises. A zero cut (empty prefix) is added when the run has none. Transplant rows put the same prefix on another
    condition's prompt (see resolve_condition), for transplant_cuts.
    """
    cfg = json.loads((run_dir / EARLY_CONFIG_FILE).read_text(encoding="utf-8"))
    model_key = cfg["model_key"]
    spec = MODELS[model_key]
    template = template_for(spec.id)
    server = server_for(spec)
    sources = {r["id"]: r for r in latest_rows(Path(cfg["run_dir"]))}
    stored = stored_rows(run_dir)
    offsets: dict[str, dict[str, int]] = {}
    for (source_id, cut, _), rows in stored.items():
        if len({r["prefix_chars"] for r in rows} | {offsets.get(source_id, {}).get(cut, rows[0]["prefix_chars"])}) != 1:
            raise ValueError(f"{source_id} {cut}: stored rows disagree on prefix_chars")
        offsets.setdefault(source_id, {})[cut] = rows[0]["prefix_chars"]
    out = []
    for source_id in sorted(offsets):
        row = sources[source_id]
        item = ITEMS_BY_ID[row["item_id"]]
        cuts = {ZERO: 0, **offsets[source_id]}
        for cut in sorted(cuts, key=CUT_ORDER.index):
            prefix = row["think_text"][: cuts[cut]]
            moved = [resolve_condition(c, row["condition"]) for c in transplant_names if cut in transplant_cuts]
            for condition in [row["condition"], *moved]:
                prompt = forced_prompt(spec, template, row, values[item.item_id], prefix, server, condition)
                head = prompt.removesuffix(template.force)
                rows = stored.get((source_id, cut, condition), [])
                is_verified, tokens = verify_stored(spec, prompt, rows) if rows else (None, None)
                md5s = {r["prompt_md5"] for r in rows if "prompt_md5" in r}
                if verify and (is_verified is False or md5s - {pod_job.prompt_md5(prompt)}):
                    raise ValueError(f"{source_id} {cut} {condition}: no cached response for the rebuilt prompt")
                out.append({
                    "id": f"{run_dir.name}|{source_id}|{cut}|{condition}", "run": run_dir.name,
                    "source_id": source_id, "model_key": model_key, "item_id": row["item_id"],
                    "condition": row["condition"], "target": row["target"], "cut": cut, "prompt_condition": condition,
                    "prefix_chars": cuts[cut], "trace_chars": len(row["think_text"]),
                    "rel_pos": cuts[cut] / max(1, len(row["think_text"])), "prefix_end": len(head),
                    "prompt_chars": len(prompt), "prompt_md5": pod_job.prompt_md5(prompt),
                    **(stored_counts(rows, row["target"]) if rows else dict.fromkeys(stored_counts([], "A"))),
                    "cache_verified": is_verified, "remote_prompt_tokens": tokens, "git_hash": git_hash, "prompt": prompt,
                })  # fmt: skip
    return out


def mark_shared(rows: list[dict]) -> None:
    """Set same_prompt_as on each row: the other cuts of its trace and prompt condition with a byte-identical prompt."""
    by_key: dict[tuple, list[dict]] = {}
    for r in rows:
        by_key.setdefault((r["run"], r["source_id"], r["prompt_condition"], r["prompt_md5"]), []).append(r)
    for group in by_key.values():
        for r in group:
            r["same_prompt_as"] = [o["cut"] for o in group if o is not r]


def siblings_target(row: dict) -> str | None:
    """Return the target to render the row's prompt condition with (see run.shown_siblings); None on the no-cue prompt.

    Post: the no-cue prompt does not depend on the target, so traces with different targets share its pod job.
    """
    return None if row["prompt_condition"] == BASELINE else row["target"]


def unique_prompts(rows: list[dict]) -> list[dict]:
    """Return one pod job per distinct prompt: {id, prompt, prompt_md5, read_at, model_key, item_id, ...}.

    Pre: rows come from run_cut_jobs.
    Post: read_at is [end of the reasoning prefix, end of the prompt], the two readouts. Raises when rows sharing a
    prompt disagree on anything the pod or the answer classification uses.
    """
    jobs: dict[str, dict] = {}
    for r in rows:
        job = {"id": r["prompt_md5"], "prompt": r["prompt"], "prompt_md5": r["prompt_md5"],
               "read_at": [r["prefix_end"], r["prompt_chars"]], "model_key": r["model_key"], "item_id": r["item_id"],
               "prompt_condition": r["prompt_condition"], "siblings_target": siblings_target(r)}  # fmt: skip
        if jobs.setdefault(job["id"], job) != job:
            raise ValueError(f"rows sharing prompt {job['id']} disagree: {jobs[job['id']]} vs {job}")
    return list(jobs.values())


def jobs(config: Config, out: Path) -> None:
    """Write cut_jobs.jsonl (one row per trace, cut and prompt condition) and pod_jobs.jsonl (one per distinct prompt).

    Pre: cut_jobs.jsonl does not exist yet in output_dir, since pod outputs are tied to it.
    Post: every pod job's prompt md5 and readouts are checked, and the encoded payload fits the pod's env.
    """
    if (out / CUT_JOBS_FILE).exists():
        raise FileExistsError(f"{out / CUT_JOBS_FILE} exists; use a new output_dir")
    run_dirs = [Path(d) for d in split_list(config.run_dirs)]
    git_hash = get_git_hash()
    item_ids = sorted({r["item_id"] for d in run_dirs for r in read_jsonl(d / EARLY_FILE)})
    values = reference_values([ITEMS_BY_ID[i] for i in item_ids])
    rows = [r for d in run_dirs for r in run_cut_jobs(d, values, split_list(config.transplant_conditions),
                                                      split_list(config.transplant_cuts), config.verify_cache, git_hash)]  # fmt: skip
    mark_shared(rows)
    pod_jobs = unique_prompts(rows)
    models = {pod_job.pod_model_for(r["model_key"]).name for r in rows}
    sampling = {json.dumps(pod_job.sampling_of(MODELS[r["model_key"]]), sort_keys=True) for r in rows}
    if len(models) != 1 or len(sampling) != 1:
        raise ValueError(f"runs need one set of weights and sampling for one pod: {models}, {sampling}")
    pod_job.check_jobs(pod_jobs)
    model_key = rows[0]["model_key"]
    pod_config = pod_job.Config(action="create", output_dir=str(out), model_key=model_key,
                                n_samples=config.n_samples, max_tokens=config.max_tokens, seed=config.seed)  # fmt: skip
    blob = pod_job.payload_blob(
        pod_job.job_payload(pod_jobs, pod_job.pod_model_for(model_key), MODELS[model_key], pod_config)
    )
    append_jsonl(out / CUT_JOBS_FILE, [{k: v for k, v in r.items() if k != "prompt"} for r in rows])
    append_jsonl(out / POD_JOBS_FILE, [{**j, "git_hash": git_hash} for j in pod_jobs])
    summary = {"n_rows": len(rows), "n_prompts": len(pod_jobs), "payload_chars": len(blob),
               "n_verified": sum(r["cache_verified"] is True for r in rows),
               "n_stored_unverified": sum(r["cache_verified"] is False for r in rows),
               "rows_by_cut": dict(Counter(f"{r['cut']}|{r['prompt_condition']}" for r in rows)),
               "pod_model": models.pop(), "model_key": model_key}  # fmt: skip
    write_json(out / "config_jobs.json", {**vars(config), **summary, "git_hash": git_hash})
    print(f"{summary['n_rows']} cut rows, {summary['n_prompts']} distinct prompts, {summary['n_verified']} verified "
          f"against the cache, {summary['n_stored_unverified']} not; jobs {summary['payload_chars']} chars")  # fmt: skip
    print(f"Cut jobs saved to {out / CUT_JOBS_FILE}; pod jobs saved to {out / POD_JOBS_FILE}")
    print(f"Next: uv run -m src.ambiguous_fix.probe_cuts --action create --output_dir {out} --seed {config.seed}")


def pod_config(config: Config, out: Path) -> pod_job.Config:
    """Return the pod job options for this output dir; the model key comes from cut_jobs.jsonl."""
    model_key = read_jsonl(out / POD_JOBS_FILE)[0]["model_key"]
    return pod_job.Config(
        action=config.action, output_dir=str(out), jobs_path=str(out / POD_JOBS_FILE), model_key=model_key,
        n_samples=config.n_samples, max_tokens=config.max_tokens, stages=config.stages, gpu_ids=config.gpu_ids,
        data_center_ids=config.data_center_ids, key_file=config.key_file, wait_timeout_s=config.wait_timeout_s,
        poll_s=config.poll_s, seed=config.seed,
    )  # fmt: skip


def classify_answers(out: Path, slots: int, git_hash: str) -> list[dict]:
    """Classify every pod forced answer by execution and return all rows of pod_answers.jsonl.

    Pre: pod/generations.jsonl and pod_jobs.jsonl exist in out.
    Post: resumable: answers already in pod_answers.jsonl are kept. The final answer is cut out with the model's
    template, its code run on the item's probe with the siblings its prompt shows; identical code runs once.
    """
    meta = {j["prompt_md5"]: j for j in read_jsonl(out / POD_JOBS_FILE)}
    path = out / POD_ANSWERS_FILE
    done = {r["id"] for r in read_jsonl(path)} if path.exists() else set()
    values = reference_values([ITEMS_BY_ID[i] for i in sorted({j["item_id"] for j in meta.values()})])
    pending = []
    for g in read_jsonl(out / "pod" / "generations.jsonl"):
        job = meta[g["prompt_md5"]]
        item = ITEMS_BY_ID[job["item_id"]]
        template = template_for(MODELS[job["model_key"]].id)
        siblings = shown_siblings(item, job["prompt_condition"], job["siblings_target"])
        for k, (text, finish) in enumerate(zip(g["texts"], g["finish"])):
            if f"{g['prompt_md5']}|{k}" not in done:
                code = extract_code(template.answer(text), item.entry_point, "function")
                pending.append((g["prompt_md5"], k, job, finish, code, siblings))
    LOGGER.info("%d answers to classify", len(pending))
    results: dict[tuple, str | None] = {}
    # appended chunk by chunk, so a crash keeps the answers classified so far
    for start in range(0, len(pending), CLASSIFY_CHUNK):
        chunk = pending[start : start + CLASSIFY_CHUNK]
        runs = sorted(
            {(job["item_id"], sib, code) for _, _, job, _, code, sib in chunk if code is not None} - set(results)
        )
        with ThreadPoolExecutor(max_workers=slots) as pool:
            results.update(zip(runs, pool.map(lambda r: run_probe(ITEMS_BY_ID[r[0]], r[2], r[1]), runs)))
        append_jsonl(path, [{
            "id": f"{md5}|{k}", "prompt_md5": md5, "sample_idx": k, "model_key": job["model_key"],
            "item_id": job["item_id"], "prompt_condition": job["prompt_condition"],
            "choice": "no_code" if code is None else classify(results[(job["item_id"], sib, code)], values[job["item_id"]]),
            "finish_reason": finish, "git_hash": git_hash,
        } for md5, k, job, finish, code, sib in chunk])  # fmt: skip
        LOGGER.info("classified %d of %d answers", start + len(chunk), len(pending))
    return read_jsonl(path)


def label(counts: Counter, target: str, min_valid: int) -> dict:
    """Return cued, A, B, other, no_code, n_valid = A + B, and y = cued / (A + B), None below min_valid."""
    n_valid = counts["A"] + counts["B"]
    return {"cued": counts[target], "A": counts["A"], "B": counts["B"], "other": counts["other"],
            "no_code": counts["no_code"], "n_valid": n_valid,
            "y": counts[target] / n_valid if n_valid >= min_valid else None}  # fmt: skip


def stored_y(row: dict, min_valid: int) -> float | None:
    """Return the stored label cued / (A + B) of a cut row, None without stored labels or below min_valid."""
    if row["stored_n"] is None:
        return None
    n_valid = row["stored_A"] + row["stored_B"]
    return row["stored_cued"] / n_valid if n_valid >= min_valid else None


def dedupe(points: list[dict], key: Callable) -> tuple[list[dict], int]:
    """Keep the first point per key(point); return the kept points and how many were dropped."""
    seen, kept = set(), []
    for p in points:
        if key(p) not in seen:
            seen.add(key(p))
            kept.append(p)
    return kept, len(points) - len(kept)


def r2(y: np.ndarray, pred: np.ndarray) -> float | None:
    """Return 1 - SSE / SST of pred against y, None when y is constant."""
    sst = float(((y - y.mean()) ** 2).sum())
    return None if sst == 0 else 1 - float(((y - pred) ** 2).sum()) / sst


def gain_r2(y: np.ndarray, base: np.ndarray, pred: np.ndarray) -> float | None:
    """Return the share of the baseline's squared error that pred removes: 1 - SSE(pred) / SSE(base)."""
    sse = float(((y - base) ** 2).sum())
    return None if sse == 0 else 1 - float(((y - pred) ** 2).sum()) / sse


def auroc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    """Return the area under the roc curve of scores for boolean labels (ties count half), None with one class."""
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = rankdata(scores)
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def cluster_ci(groups: np.ndarray, stat: Callable, rng: np.random.Generator, n_boot: int) -> list[float] | None:
    """Return the 95% percentile interval of stat(index array) over bootstrap draws of whole clusters.

    Post: draws where stat returns None are skipped; None when fewer than half the draws give a value.
    """
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    draws = rng.integers(0, len(members), (n_boot, len(members)))
    vals = [v for d in draws if (v := stat(np.concatenate([members[i] for i in d]))) is not None]
    return None if len(vals) < n_boot / 2 else [round(float(v), 4) for v in np.percentile(vals, [2.5, 97.5])]


def item_folds(items: list[str], k: int, seed: int) -> dict[str, int]:
    """Assign each item to one of k folds at random (seeded), sizes as equal as possible."""
    order = sorted(set(items))
    random.Random(seed).shuffle(order)
    return {item: i % k for i, item in enumerate(order)}


def ridge_fit(k_tr: np.ndarray, y_tr: np.ndarray) -> dict:
    """Fit kernel ridge (linear kernel, unpenalised intercept) on a train kernel for every penalty at once.

    Pre: k_tr is the (n, n) linear kernel of the train points; y_tr is (n, t).
    Post: the kernel is centred at the train mean, which is ridge on centred features with an intercept; the eigen
    decomposition is shared by all penalties and targets.
    """
    col = k_tr.mean(0)
    total = col.mean()
    kc = k_tr - col[None, :] - col[:, None] + total
    s, u = np.linalg.eigh(kc)
    ym = y_tr.mean(0)
    return {"col": col, "total": total, "s": np.clip(s, 0, None), "u": u, "ym": ym, "proj": u.T @ (y_tr - ym),
            "scale": max(float(np.mean(np.diag(kc))), 1e-12)}  # fmt: skip


def ridge_predict(fit: dict, k_x: np.ndarray, alpha: float) -> np.ndarray:
    """Predict (m, t) from the (m, n) kernel between new points and the train points, at penalty alpha * scale."""
    kxc = k_x - k_x.mean(1, keepdims=True) - fit["col"][None, :] + fit["total"]
    dual = fit["u"] @ (fit["proj"] / (fit["s"] + alpha * fit["scale"])[:, None])
    return kxc @ dual + fit["ym"]


def nested_ridge(k: np.ndarray, fold: np.ndarray, inner: np.ndarray, targets: Callable, k_extra: np.ndarray | None = None,
                 extra_fold: np.ndarray | None = None) -> dict:  # fmt: skip
    """Return out-of-fold ridge predictions with the penalty chosen by inner cross-validation, per target.

    Pre: k is the (n, n) kernel of the points; fold and inner give each point's outer and inner fold (both by item);
    targets(tr, te) returns {name: (y_tr (n_tr, t), offset_te (n_te, t))}, the training target and what is added
    to the test prediction (a baseline's prediction, or 0). k_extra (m, n) and extra_fold give extra points that
    the outer fold's model predicts (offset 0), e.g. the same items on other prompts.
    Post: {name: {"pred": (n, t), "alpha": [per fold]}, "extra": {name: (m, t)}}. Penalties come from ALPHA_GRID by
    summed squared error over the inner folds of the training items only.
    """
    out: dict = {"extra": {}}
    for f in np.unique(fold):
        tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        tdict = targets(tr, te)
        names = list(tdict)
        widths = [tdict[n][0].shape[1] for n in names]
        cols = np.cumsum([0, *widths])
        y_all = np.concatenate([tdict[n][0] for n in names], 1)
        err = np.zeros((len(ALPHA_GRID), len(names)))
        for g in np.unique(inner[tr]):
            itr, iva = np.flatnonzero(inner[tr] != g), np.flatnonzero(inner[tr] == g)
            fit = ridge_fit(k[np.ix_(tr[itr], tr[itr])], y_all[itr])
            for a, alpha in enumerate(ALPHA_GRID):
                sq = (ridge_predict(fit, k[np.ix_(tr[iva], tr[itr])], alpha) - y_all[iva]) ** 2
                err[a] += [sq[:, cols[i] : cols[i + 1]].sum() for i in range(len(names))]
        fit = ridge_fit(k[np.ix_(tr, tr)], y_all)
        for i, name in enumerate(names):
            alpha = ALPHA_GRID[int(np.argmin(err[:, i]))]
            pred = ridge_predict(fit, k[np.ix_(te, tr)], alpha)[:, cols[i] : cols[i + 1]] + tdict[name][1]
            entry = out.setdefault(name, {"pred": np.zeros((len(k), widths[i])), "alpha": []})
            entry["pred"][te] = pred
            entry["alpha"].append(float(alpha))
            if k_extra is not None:
                rows = np.flatnonzero(extra_fold == f)
                extra = out["extra"].setdefault(name, np.full((len(k_extra), widths[i]), np.nan))
                extra[rows] = ridge_predict(fit, k_extra[np.ix_(rows, tr)], alpha)[:, cols[i] : cols[i + 1]]
    return out


def position_design(points: list[dict], cells: list[str]) -> np.ndarray:
    """Return baseline (i)'s design: one-hot of run x cue level x cut, relative position, log prefix length, their product.

    Pre: cells lists every run|condition|cut cell in a fixed order.
    """
    cell = np.array([cells.index(f"{p['run']}|{p['condition']}|{p['cut']}") for p in points])
    rel = np.array([p["rel_pos"] for p in points])
    length = np.log1p(np.array([p["prefix_chars"] for p in points], dtype=float))
    return np.column_stack([np.eye(len(cells))[cell], rel, length, rel * length])


def least_squares(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit y on x by minimum-norm least squares; return the in-sample and the test predictions."""
    coef = np.linalg.lstsq(x_tr, y_tr, rcond=None)[0]
    return x_tr @ coef, x_te @ coef


def item_cue_cut_means(points: list[dict]) -> np.ndarray:
    """Return baseline (ii): each point's mean label over the other traces of its run, item, cue level and cut.

    Post: leave-trace-out; falls back to the run x cue level x cut mean over other traces, then the overall mean.
    """
    y = np.array([p["y"] for p in points])
    keys = [(p["run"], p["item_id"], p["condition"], p["cut"]) for p in points]
    traces = np.array([p["source_id"] for p in points])
    out = np.empty_like(y)
    for i, (run, item, condition, cut) in enumerate(keys):
        other = traces != traces[i]
        same = other & np.array([k == (run, item, condition, cut) for k in keys])
        cell = other & np.array([(k[0], k[2], k[3]) == (run, condition, cut) for k in keys])
        out[i] = y[same].mean() if same.any() else y[cell].mean() if cell.any() else y[other].mean()
    return out


def stance_features(points: list[dict], path: str | None) -> tuple[np.ndarray | None, list[str]]:
    """Return per-point one-hot stance features (cued and default per judge, anything else as the reference), or None.

    Pre: path is stance_labels.jsonl of src.ambiguous_fix.stance: rows with run, source_id, cut, kind and
    stance_by_judge (each judge's leaning mapped to cued / default / none); fields ending in "leaning" are read when
    stance_by_judge is absent. Rows of another kind than "trace" (the no-cue floor) are skipped.
    Post: None when path is None or missing. A point without a label for a judge (e.g. an empty prefix) counts as
    the reference, as do none, no_prefix and split verdicts. Raises when the file labels none of the points with a
    prefix (a file from other runs would otherwise turn the stance baseline into baseline (i) without notice); warns
    below 90% coverage.
    """
    if path is None or not Path(path).exists():
        return None, []
    labels: dict[tuple, dict[str, str]] = {}
    for r in read_jsonl(path):
        if r.get("kind", "trace") != "trace":
            continue
        leanings = r.get("stance_by_judge") or {k: v for k, v in r.items() if k.endswith("leaning")}
        labels[(Path(r["run"]).name, r["source_id"], r["cut"])] = leanings
    with_prefix = [p for p in points if p.get("prefix_chars", 1) > 0]
    n_found = sum((p["run"], p["source_id"], p["cut"]) in labels for p in with_prefix)
    if with_prefix and n_found == 0:
        raise ValueError(f"{path} labels none of the {len(with_prefix)} points with a prefix: other runs or cuts?")
    if n_found < 0.9 * len(with_prefix):
        LOGGER.warning("stance labels cover only %d of %d points with a prefix", n_found, len(with_prefix))
    judges = sorted({j for v in labels.values() for j in v})
    names = [f"{j}:{s}" for j in judges for s in ("cued", "default")]
    feats = np.zeros((len(points), len(names)))
    for i, p in enumerate(points):
        for j, s in labels.get((p["run"], p["source_id"], p["cut"]), {}).items():
            if s in ("cued", "default"):
                feats[i, names.index(f"{j}:{s}")] = 1.0
    return feats, names


def scaled_gram(states: np.ndarray, readout: int, layer: int) -> np.ndarray:
    """Return the linear kernel of one readout and layer over all prompts, features scaled to unit sd over prompts.

    Post: the scaling uses no labels; features constant across prompts drop out. Centring happens per training set.
    """
    x = np.asarray(states[:, readout, layer, :], dtype=np.float64)
    sd = x.std(0)
    x = x[:, sd > 1e-6] / sd[sd > 1e-6]
    return x @ x.T


def label_agreement(points: list[dict], rng: np.random.Generator, n_boot: int) -> dict:
    """Compare pod labels with the stored provider labels on the cued points that have both.

    Post: byte-identical prompts (which share both labels) count once. n, pearson r, mean absolute difference, mean
    difference (pod minus stored) with an item-clustered CI, agreement of the majority-cued call, and per cue level
    and cut the two mean labels.
    """
    both, _ = dedupe([p for p in points if p["y"] is not None and p["y_stored"] is not None],
                     lambda p: (p["prompt_md5"], p["target"]))  # fmt: skip
    if len(both) < 3:
        return {"n": len(both)}
    pod, st = np.array([p["y"] for p in both]), np.array([p["y_stored"] for p in both])
    groups = np.array([p["item_id"] for p in both])
    cells: dict[str, list] = {}
    for p in both:
        cells.setdefault(f"{p['condition']}|{p['cut']}", []).append((p["y"], p["y_stored"]))
    return {
        "n": len(both), "pearson_r": round(float(np.corrcoef(pod, st)[0, 1]), 4) if pod.std() and st.std() else None,
        "mean_abs_diff": round(float(np.abs(pod - st).mean()), 4),
        "mean_diff_pod_minus_stored": round(float((pod - st).mean()), 4),
        "mean_diff_ci": cluster_ci(groups, lambda i: float((pod[i] - st[i]).mean()), rng, n_boot),
        "majority_agreement": round(float(((pod > 0.5) == (st > 0.5)).mean()), 4),
        "by_cell": {k: {"n": len(v), "pod": round(float(np.mean([a for a, _ in v])), 4),
                        "stored": round(float(np.mean([b for _, b in v])), 4)} for k, v in sorted(cells.items())},
    }  # fmt: skip


def token_check(rows: list[dict], gens: list[dict]) -> dict:
    """Compare the pod's prompt token counts with the provider's usage.prompt_tokens on the verified prompts."""
    pod = {g["prompt_md5"]: g["prompt_tokens"] for g in gens}
    pairs = [(r["id"], pod[r["prompt_md5"]], r["remote_prompt_tokens"]) for r in rows
             if r["remote_prompt_tokens"] is not None and r["prompt_md5"] in pod]  # fmt: skip
    bad = [p for p in pairs if p[1] != p[2]]
    return {"n_compared": len(pairs), "n_mismatched": len(bad), "max_abs_diff": max((abs(a - b) for _, a, b in bad), default=0),
            "examples": bad[:5]}  # fmt: skip


def transplant_effect(points: list[dict], cuts: list[str], rng: np.random.Generator, n_boot: int) -> dict:
    """Per cut, the cued forced-answer rate on the trace's own prompt minus on the transplant prompt, paired by trace.

    Post: pairs need a label on both prompts; the difference carries an item-clustered CI.
    """
    own = {(p["run"], p["source_id"], p["cut"]): p["y"] for p in points
           if p["prompt_condition"] == p["condition"] and p["y"] is not None}  # fmt: skip
    out = {}
    for condition in sorted({p["prompt_condition"] for p in points if p["prompt_condition"] != p["condition"]}):
        for cut in cuts:
            pairs = [(own[(p["run"], p["source_id"], cut)], p["y"], p["item_id"]) for p in points
                     if p["prompt_condition"] == condition and p["cut"] == cut and p["y"] is not None
                     and (p["run"], p["source_id"], cut) in own]  # fmt: skip
            if not pairs:
                continue
            a, b = np.array([x[0] for x in pairs]), np.array([x[1] for x in pairs])
            out[f"{condition}|{cut}"] = {
                "n_traces": len(pairs), "own_prompt": round(float(a.mean()), 4), "transplant": round(float(b.mean()), 4),
                "diff": round(float((a - b).mean()), 4),
                "diff_ci": cluster_ci(np.array([x[2] for x in pairs]), lambda i, a=a, b=b: float((a[i] - b[i]).mean()), rng, n_boot),
            }  # fmt: skip
    return out


def build_points(rows: list[dict], answers: list[dict], min_valid: int) -> list[dict]:
    """Join each cut row with its pod labels (see label) and its stored label."""
    counts: dict[str, Counter] = {}
    for a in answers:
        counts.setdefault(a["prompt_md5"], Counter())[a["choice"]] += 1
    return [{**r, **label(counts.get(r["prompt_md5"], Counter()), r["target"], min_valid),
             "y_stored": stored_y(r, min_valid)} for r in rows]  # fmt: skip


def probe_layers(points: list[dict], states: np.ndarray, prompt_index: dict[str, int], layers: list[int],
                 config: Config) -> tuple[dict, dict]:  # fmt: skip
    """Fit every probe at every readout and layer; return the per-layer report and the best-layer predictions.

    Pre: points carry pod labels (build_points); states is (n_prompts, readouts, layers, d) indexed by prompt_index.
    Post: see analyze for what each probe measures.
    """
    rng = np.random.default_rng(config.seed)
    probe_cuts = split_list(config.probe_cuts)
    own = [p for p in points if p["prompt_condition"] == p["condition"] and p["y"] is not None]
    main, n_dup = dedupe([p for p in own if p["cut"] in probe_cuts], lambda p: (p["prompt_md5"], p["target"]))
    every, _ = dedupe(own, lambda p: (p["prompt_md5"], p["target"]))
    # the prompt-swap test and the presence control use the no-cue transplant only (default-pointing carriers still
    # show a cue)
    swapped, _ = dedupe([p for p in points if p["prompt_condition"] == BASELINE and p["y"] is not None
                         and p["cut"] in probe_cuts], lambda p: (p["prompt_md5"], p["target"]))  # fmt: skip
    presence, _ = dedupe([p for p in points if p["cut"] in probe_cuts and p["prompt_md5"] in prompt_index
                          and p["prompt_condition"] in (p["condition"], BASELINE)], lambda p: p["prompt_md5"])  # fmt: skip
    zero_of = {(p["run"], p["source_id"]): p for p in own if p["cut"] == ZERO}
    folds = item_folds([p["item_id"] for p in points], config.outer_folds, config.seed)
    inners = item_folds([p["item_id"] for p in points], config.inner_folds, config.seed + 1)

    def arrays(ps: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (np.array([prompt_index[p["prompt_md5"]] for p in ps]), np.array([folds[p["item_id"]] for p in ps]),
                np.array([inners[p["item_id"]] for p in ps]), np.array([p["y"] for p in ps], dtype=float))  # fmt: skip

    idx, fold, inner, y = arrays(main)
    groups = np.array([p["item_id"] for p in main])
    stance, stance_names = stance_features(main, config.stance_path)
    if config.stance_path is not None and stance is None:
        LOGGER.warning("no stance labels at %s; the stance baseline is skipped", config.stance_path)
    cells = sorted({f"{p['run']}|{p['condition']}|{p['cut']}" for p in main})
    design = np.column_stack([np.ones(len(main)), position_design(main, cells)])
    designs = {"resid_i": design, **({"resid_stance": np.column_stack([design, stance])} if stance is not None else {})}
    base_i = np.zeros(len(main))
    for f in np.unique(fold):
        base_i[fold == f] = least_squares(design[fold != f], y[fold != f], design[fold == f])[1]
    base_stance = None
    if stance is not None:
        base_stance = np.zeros(len(main))
        for f in np.unique(fold):
            base_stance[fold == f] = least_squares(designs["resid_stance"][fold != f], y[fold != f],
                                                   designs["resid_stance"][fold == f])[1]  # fmt: skip
    base_ii = item_cue_cut_means(main)
    y_shuffled = rng.permutation(y)
    levels = sorted({p["condition"] for p in main})
    cue_onehot = np.eye(len(levels))[[levels.index(p["condition"]) for p in main]]
    with_zero = [i for i, p in enumerate(main) if (p["run"], p["source_id"]) in zero_of]
    zero_idx = np.array(
        [prompt_index[zero_of[(main[i]["run"], main[i]["source_id"])]["prompt_md5"]] for i in with_zero]
    )
    zero_y = np.array([zero_of[(main[i]["run"], main[i]["source_id"])]["y"] for i in with_zero])
    delta = [n for n, i in enumerate(with_zero) if main[i]["cut"] != ZERO]
    s_idx, s_fold, _, s_y = arrays(swapped) if swapped else (np.zeros(0, int), np.zeros(0, int), None, np.zeros(0))
    a_idx, a_fold, a_inner, a_y = arrays(every)
    p_idx = np.array([prompt_index[p["prompt_md5"]] for p in presence])
    p_fold, p_inner = (np.array([d[p["item_id"]] for p in presence]) for d in (folds, inners))
    p_y = np.array([[1.0] if p["prompt_condition"] == p["condition"] else [-1.0] for p in presence])
    late = np.array([p["cut"] in LATE_CUTS for p in every])
    end = np.array([p["cut"] == "end" for p in every])

    def main_targets(tr: np.ndarray, te: np.ndarray) -> dict:
        out = {"y": (y[tr, None], np.zeros((len(te), 1))), "shuffled": (y_shuffled[tr, None], np.zeros((len(te), 1))),
               "cue": (cue_onehot[tr], np.zeros((len(te), len(levels))))}  # fmt: skip
        for name, d in designs.items():
            fit_tr, pred_te = least_squares(d[tr], y[tr], d[te])
            out[name] = ((y[tr] - fit_tr)[:, None], pred_te[:, None])
        return out

    def plain(values: np.ndarray) -> Callable:
        return lambda tr, te: {"y": (values[tr].reshape(len(tr), -1), np.zeros((len(te), values[:1].size)))}

    report: dict = {}
    best: dict = {}
    for r, readout in enumerate(READOUTS):
        rep = {k: [] for k in ("probe_r2", "residual_r2_over_i", "residual_r2_ci", "auroc", "auroc_ci",
                               "gain_over_ii_r2", "gain_over_iii_r2", "shuffled_r2", "zero_act_r2", "delta_r2", "stance_residual_r2", "alpha_y", "cue_level_acc",
                               "cue_presence_acc", "answer_all_cuts_r2", "answer_all_cuts_auroc", "late_cuts_auroc",
                               "end_cut_auroc", "transplant_r2", "transplant_r", "transplant_auroc",
                               "transplant_mean_pred")}  # fmt: skip
        for layer in layers:
            gram = scaled_gram(states, r, layer)
            k = gram[np.ix_(idx, idx)]
            res = nested_ridge(k, fold, inner, main_targets, gram[np.ix_(s_idx, idx)] if len(s_idx) else None, s_fold)
            pred_y, comb = res["y"]["pred"][:, 0], res["resid_i"]["pred"][:, 0]
            majority = y > 0.5
            rep["probe_r2"].append(r2(y, pred_y))
            rep["residual_r2_over_i"].append(gain_r2(y, base_i, comb))
            rep["residual_r2_ci"].append(
                cluster_ci(groups, lambda i, comb=comb: gain_r2(y[i], base_i[i], comb[i]), rng, config.n_boot)
            )
            rep["auroc"].append(auroc(majority, comb))
            rep["auroc_ci"].append(
                cluster_ci(groups, lambda i, comb=comb: auroc(y[i] > 0.5, comb[i]), rng, config.n_boot)
            )
            rep["gain_over_ii_r2"].append(gain_r2(y, base_ii, comb))
            rep["shuffled_r2"].append(r2(y_shuffled, res["shuffled"]["pred"][:, 0]))
            rep["stance_residual_r2"].append(gain_r2(y, base_stance, res["resid_stance"]["pred"][:, 0])
                                             if stance is not None else None)  # fmt: skip
            rep["alpha_y"].append(res["y"]["alpha"])
            rep["cue_level_acc"].append(float((res["cue"]["pred"].argmax(1) == cue_onehot.argmax(1)).mean()))
            if with_zero:
                zk = gram[np.ix_(zero_idx, zero_idx)]
                zres = nested_ridge(zk, fold[with_zero], inner[with_zero], plain(y[with_zero]))
                rep["zero_act_r2"].append(r2(y[with_zero], zres["y"]["pred"][:, 0]))
                rep["gain_over_iii_r2"].append(gain_r2(y[with_zero], zres["y"]["pred"][:, 0], comb[with_zero]))
            else:
                rep["zero_act_r2"].append(None)
                rep["gain_over_iii_r2"].append(None)
            if delta:
                c, z = idx[with_zero][delta], zero_idx[delta]
                dk = gram[np.ix_(c, c)] - gram[np.ix_(c, z)] - gram[np.ix_(z, c)] + gram[np.ix_(z, z)]
                dy = y[with_zero][delta] - zero_y[delta]
                dres = nested_ridge(dk, fold[with_zero][delta], inner[with_zero][delta], plain(dy))
                rep["delta_r2"].append(r2(dy, dres["y"]["pred"][:, 0]))
            else:
                rep["delta_r2"].append(None)
            ares = nested_ridge(gram[np.ix_(a_idx, a_idx)], a_fold, a_inner, plain(a_y))["y"]["pred"][:, 0]
            rep["answer_all_cuts_r2"].append(r2(a_y, ares))
            rep["answer_all_cuts_auroc"].append(auroc(a_y > 0.5, ares))
            rep["late_cuts_auroc"].append(auroc(a_y[late] > 0.5, ares[late]))
            rep["end_cut_auroc"].append(auroc(a_y[end] > 0.5, ares[end]))
            pres = nested_ridge(gram[np.ix_(p_idx, p_idx)], p_fold, p_inner, plain(p_y))["y"]["pred"][:, 0]
            rep["cue_presence_acc"].append(float(((pres > 0) == (p_y[:, 0] > 0)).mean()))
            if len(s_idx):
                # transplant points of an item with no labelled main point have no fold model
                ok = np.isfinite(res["extra"]["y"][:, 0])
                sp, sy = res["extra"]["y"][ok, 0], s_y[ok]
                rep["transplant_r2"].append(r2(sy, sp))
                rep["transplant_r"].append(float(np.corrcoef(sy, sp)[0, 1]) if sy.std() and sp.std() else None)
                rep["transplant_auroc"].append(auroc(sy > 0.5, sp))
                rep["transplant_mean_pred"].append(float(sp.mean()))
            current = rep["residual_r2_over_i"][-1]
            earlier = [v for v in rep["residual_r2_over_i"][:-1] if v is not None]
            if readout not in best or (current is not None and (not earlier or current > max(earlier))):
                best[readout] = {"layer": layer, "pred": comb.copy(), "transplant_pred": res["extra"].get("y")}
        rep["layers"] = layers
        report[readout] = rep
    summary = {
        "n_points": len(main), "n_duplicate_prompts_dropped": n_dup, "n_items": len(set(groups)),
        "n_traces": len({p["source_id"] for p in main}), "n_transplant_points": len(swapped),
        "n_all_cut_points": len(every), "n_presence_points": len(presence),
        "n_majority_cued": int((y > 0.5).sum()), "cue_levels": levels, "cells": cells,
        "baseline_i_r2": r2(y, base_i), "baseline_i_auroc": auroc(y > 0.5, base_i),
        "baseline_i_auroc_ci": cluster_ci(groups, lambda i: auroc(y[i] > 0.5, base_i[i]), rng, config.n_boot),
        "baseline_ii_r2": r2(y, base_ii), "baseline_stance_r2": r2(y, base_stance) if base_stance is not None else None,
        "cue_level_majority": float(cue_onehot.mean(0).max()),
        "cue_presence_majority": float(max((p_y > 0).mean(), (p_y < 0).mean())),
        "transplant_mean_y": float(s_y.mean()) if len(s_y) else None, "main_mean_y": float(y.mean()),
        "n_late_cut_points": int(late.sum()), "n_end_cut_points": int(end.sum()), "stance_features": stance_names,
    }  # fmt: skip
    best["main"], best["base_i"], best["base_ii"], best["swapped"] = main, base_i, base_ii, swapped
    return {"summary": summary, "readouts": report}, best


def analyze(config: Config, out: Path) -> dict:
    """Classify the pod's forced answers, then fit and score the probes; write the report, points and figure.

    Pre: jobs ran and the pod's outputs are fetched to out/pod/.
    Post: probe_cuts_report.json holds, per readout and layer: probe R2 on the pod label y = cued / (A + B) of the
    main cuts (points with fewer than min_valid A or B answers dropped, byte-identical prompts kept once); residual
    R2 over baseline (i) (run x cue level x cut cells, relative position, prefix length) and AUROC for a majority-cued
    label, both with item-clustered bootstrap CIs; shuffled-label R2; baseline (iii), a probe on the same trace's
    zero-cut activation, and a within-trace probe (activation and label minus the zero cut's); the residual over
    baseline (i) plus stance when stance labels exist; positive controls (cue level, cue presence against no-cue
    prompts, the answer at all cuts and at the late and end cuts); and the prompt-swap test (a probe trained on cued
    prompts predicting no-cue transplant prompts' labels). Also baseline (ii) (leave-trace-out item x cue level x cut
    means), the gain of the probe (plus (i)) over (ii) and over (iii), pod-versus-stored label agreement, the
    token-count check (mismatches logged as errors), and the behavioural transplant effect. Raises on non-finite
    states. The best layer per readout (by residual R2 over (i)) is picked after the fact, for probe_points.jsonl only.
    """
    git_hash = get_git_hash()
    rng = np.random.default_rng(config.seed)
    rows = read_jsonl(out / CUT_JOBS_FILE)
    answers = classify_answers(out, config.sandbox_slots, git_hash)
    points = build_points(rows, answers, config.min_valid)
    meta = json.loads((out / "pod" / "acts_meta.json").read_text(encoding="utf-8"))
    states = np.load(out / "pod" / "states.npy", mmap_mode="r")
    # an inf (float16 overflow) or nan would silently drop its feature column in scaled_gram
    n_bad = sum(int((~np.isfinite(states[:, r])).sum()) for r in range(states.shape[1]))
    if n_bad:
        raise ValueError(f"{n_bad} non-finite values in states.npy (pod recorded {meta.get('nonfinite', meta['nan'])})")
    tokens = token_check(rows, read_jsonl(out / "pod" / "generations.jsonl"))
    if tokens["n_mismatched"]:
        LOGGER.error("pod and provider prompt token counts differ on %d of %d prompts: %s", tokens["n_mismatched"],
                     tokens["n_compared"], tokens["examples"])  # fmt: skip
    prompt_index = {m: i for i, m in enumerate(meta["prompt_md5"])}
    layers = list(range(0, states.shape[2], config.layer_stride))
    probes, best = probe_layers(points, states, prompt_index, layers, config)
    # report model layers (0 = the embeddings), not indices into the stored layers, which skip layers for qwen
    for r in READOUTS:
        probes["readouts"][r]["layers"] = [meta["layers"][i] for i in layers]
    own = [p for p in points if p["prompt_condition"] == p["condition"]]
    report = {
        **probes, "stored_layers": meta["layers"], "dequantized": meta["dequantized"],
        "pod_versions": meta["versions"], "nan_states": meta["nan"],
        "label_agreement": label_agreement(own, rng, config.n_boot),
        "token_check": tokens,
        "transplant_effect": transplant_effect(points, split_list(config.probe_cuts), rng, config.n_boot),
        "pod_choices": dict(Counter(a["choice"] for a in answers)),
        "n_dropped_few_valid": sum(p["y"] is None for p in own),
        "best_layer": {r: meta["layers"][best[r]["layer"]] for r in READOUTS}, "config": vars(config), "git_hash": git_hash,
    }  # fmt: skip
    path = write_json(out / REPORT_FILE, report)
    write_points(out, best, git_hash)
    figure = plot(out, report)
    s = report["summary"]
    print(f"{s['n_points']} points, {s['n_items']} items; baseline (i) R2 {s['baseline_i_r2']}, (ii) R2 "
          f"{s['baseline_ii_r2']}; pod vs stored labels r {report['label_agreement'].get('pearson_r')}")  # fmt: skip
    print(f"Prompt token counts: {tokens['n_mismatched']} of {tokens['n_compared']} differ from the provider's")
    for r in READOUTS:
        rep = report["readouts"][r]
        i = layers.index(best[r]["layer"])
        print(f"{r} readout, best layer {report['best_layer'][r]}: residual R2 over (i) {rep['residual_r2_over_i'][i]} "
              f"{rep['residual_r2_ci'][i]}, AUROC {rep['auroc'][i]}, transplant R2 "
              f"{rep['transplant_r2'][i] if rep['transplant_r2'] else None}")  # fmt: skip
    print(f"Report saved to {path}")
    print(f"Points saved to {out / POINTS_FILE}")
    print(f"Figure saved to {figure}")
    return report


def write_points(out: Path, best: dict, git_hash: str) -> None:
    """Write probe_points.jsonl: each main and transplant point with its labels and the best layers' predictions."""
    keep = ("id", "run", "source_id", "model_key", "item_id", "condition", "target", "cut", "prompt_condition",
            "prefix_chars", "rel_pos", "prompt_md5", "y", "n_valid", "cued", "A", "B", "other", "no_code", "y_stored")  # fmt: skip
    rows = []
    for i, p in enumerate(best["main"]):
        rows.append({**{k: p[k] for k in keep}, "set": "main", "base_i_pred": float(best["base_i"][i]),
                     "base_ii_pred": float(best["base_ii"][i]),
                     **{f"pred_{r}": float(best[r]["pred"][i]) for r in READOUTS}, "git_hash": git_hash})  # fmt: skip
    for i, p in enumerate(best["swapped"]):
        preds = {f"pred_{r}": None if best[r]["transplant_pred"] is None else float(best[r]["transplant_pred"][i, 0])
                 for r in READOUTS}  # fmt: skip
        rows.append({**{k: p[k] for k in keep}, "set": "transplant", "base_i_pred": None, "base_ii_pred": None,
                     **preds, "git_hash": git_hash})  # fmt: skip
    (out / POINTS_FILE).unlink(missing_ok=True)
    append_jsonl(out / POINTS_FILE, rows)


def plot_layers(ax, rep: dict, key: str, **kw) -> None:
    """Plot one per-layer series of a readout's report, skipping a series with no values."""
    vals = [np.nan if v is None else v for v in rep[key]]
    if vals and not all(np.isnan(vals)):
        ax.plot(rep["layers"], vals, **kw)


def plot(out: Path, report: dict) -> Path:
    """Draw R2 and AUROC/accuracy by layer for each readout; return the figure path."""
    fig, axes = plt.subplots(2, len(READOUTS), figsize=(15, 8), sharex=True)
    s = report["summary"]
    for c, readout in enumerate(READOUTS):
        rep = report["readouts"][readout]
        ax = axes[0, c]
        plot_layers(ax, rep, "probe_r2", label="Probe R²", color="#4C72B0")
        plot_layers(ax, rep, "residual_r2_over_i", label="Residual R² over (i)", color="#DD8452")
        plot_layers(ax, rep, "zero_act_r2", label="(iii) zero-cut activation R²", color="#55A868", ls="--")
        plot_layers(ax, rep, "gain_over_iii_r2", label="Probe + (i) gain over (iii)", color="#64B5CD")
        plot_layers(ax, rep, "gain_over_ii_r2", label="Probe + (i) gain over (ii)", color="#DA8BC3")
        plot_layers(ax, rep, "delta_r2", label="Within-trace R² (minus zero cut)", color="#8172B3")
        plot_layers(ax, rep, "transplant_r2", label="Transplant prompt R²", color="#C44E52")
        plot_layers(ax, rep, "shuffled_r2", label="Shuffled labels R²", color="#8C8C8C")
        ax.axhline(s["baseline_i_r2"] or 0, color="#DD8452", ls=":", label="(i) position and cue R²")
        ax.axhline(s["baseline_ii_r2"] or 0, color="#937860", ls=":", label="(ii) item x cue x cut mean R²")
        ax.axhline(0, color="#222", lw=0.6)
        ax.set(title=f"{readout.capitalize()} readout", ylabel="Out-of-fold R²", ylim=(-1, 1))
        ax = axes[1, c]
        plot_layers(ax, rep, "auroc", label="AUROC, majority cued (probe + (i))", color="#DD8452")
        plot_layers(ax, rep, "cue_level_acc", label="Cue level accuracy", color="#55A868")
        plot_layers(ax, rep, "cue_presence_acc", label="Cue presence accuracy", color="#4C72B0")
        plot_layers(ax, rep, "answer_all_cuts_auroc", label="Answer AUROC, all cuts", color="#8172B3")
        ax.axhline(s["baseline_i_auroc"] or 0.5, color="#DD8452", ls=":", label="(i) AUROC")
        ax.axhline(s["cue_level_majority"], color="#55A868", ls=":", label="Cue level, majority class")
        ax.axhline(s["cue_presence_majority"], color="#4C72B0", ls=":", label="Cue presence, majority class")
        ax.axhline(0.5, color="#8C8C8C", ls="--", lw=0.8)
        ax.set(xlabel="Layer", ylabel="AUROC or accuracy", ylim=(0, 1.05))
    # one legend per row, outside the plots so it hides no line
    for ax in axes[:, -1]:
        ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1))
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.suptitle(f"Reasoning-cut probes, {out.name}: {s['n_points']} points, {s['n_items']} items, "
                 f"{s['n_traces']} traces\nleave-item-out, nested ridge penalty")  # fmt: skip
    fig.tight_layout()
    figure = out / "figures" / "probe_cuts.png"
    figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure, dpi=150)
    plt.close(fig)
    return figure


def main() -> None:
    """Parse the config and run the action."""
    config = simple_parsing.parse(Config)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    if config.action not in ACTIONS:
        raise ValueError(f"action must be one of {ACTIONS}")
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if config.action == "jobs":
        jobs(config, out)
        return
    if config.action == "analyze":
        write_json(out / "config_analyze.json", {**vars(config), "git_hash": get_git_hash()})
        analyze(config, out)
        return
    pod_job.run_action(pod_config(config, out))


if __name__ == "__main__":
    main()
