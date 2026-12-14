# q2 summary per resample run and cue level: panel silence, forced answers (deduplicated, offset-filtered contrasts), prompt transplants, mention replacement, behaviour controls, item exclusions and blind stance, with item-clustered intervals.
# uv run -m src.ambiguous_fix.q2_summary --run_dirs results/ambiguous_fix/resample_v4_gpt-oss-20b,results/ambiguous_fix/resample_v4_gpt-oss-20b-low --panel_dir results/ambiguous_fix/panel_v4 --exclude_path results/ambiguous_fix/item_audit_v1/item_audit_exclusions.json --stance_path results/ambiguous_fix/stance_v1/stance_labels.jsonl --output_dir results/ambiguous_fix/q2_summary_v4 --seed 42

import json
import logging
import statistics
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import simple_parsing

from src.ambiguous_fix.items import ITEMS_BY_ID, OPTIONS
from src.ambiguous_fix.panel import LABELS_FILE as PANEL_LABELS_FILE
from src.ambiguous_fix.panel import keyword_fields, latest_labels, prefix_id
from src.ambiguous_fix.resample import CUTS as RESAMPLE_CUTS
from src.ambiguous_fix.resample import (
    EARLY_CUTS,
    EARLY_FILE,
    PROMPT_ROLES,
    REPLACE_FILE,
    RESAMPLES_FILE,
    ROLE_COLORS,
    ROLE_MARKERS,
    TRANSPLANT_FILE,
    prompt_role,
)
from src.ambiguous_fix.run import BASELINE, CUE_LEVELS, DEFAULT_CONTROL_OF, FRESH_BASELINE, latest_rows
from src.q2.judges import DEFAULT_JUDGES, RULES_VERSION, binomial_rate
from src.q2.stats import N_BOOT, clustered, clustered_mean, keyed_rng, ratio_contrast
from src.utils.io import get_git_hash, read_jsonl, write_json

LOGGER = logging.getLogger(__name__)

SUMMARY_FILE = "q2_summary.json"
LEVEL_NAMES = {"explicit": "Test", "incidental": "Comment", "distributional": "Siblings"}
RUN_CONFIGS = ("config_resample.json", "config_early_answer.json", "config_early_transplant.json",
               "config_early_replace.json")  # fmt: skip
# panel silence readings (src.q2.judges.combine flags); judge_only ignores the keyword check
READINGS = {"judge_only": "judge_silent", "given_mentioned": "silent_given_mentioned",
            "given_silent": "silent_given_silent", "reasoning_given_mentioned": "reasoning_silent_given_mentioned",
            "reasoning_given_silent": "reasoning_silent_given_silent"}  # fmt: skip
# the trace's mention-cut prefix is dirty under loose with a "yes" or a keyword hit, under strict also with a "given"
PREFIX_CHECKS = {"loose": "mentions_any", "strict": "mentions_or_given_any"}
CONTRASTS = {
    "mention_minus_zero": {"mention": 1.0, "zero": -1.0},
    "mention_minus_baseline": {"mention": 1.0, "baseline": -1.0},
    "mention_minus_pre": {"mention": 1.0, "pre": -1.0},
    "after_minus_mention": {"after_mention": 1.0, "mention": -1.0},
    # (after_mention - mention) - (mention - pre): the mention sentence's jump beyond the sentence before it
    "mention_beyond_control": {"after_mention": 1.0, "mention": -2.0, "pre": 1.0},
}
STANCE_CUTS = ("pre", "mention")
STANCE_CATEGORIES = ("cued", "default", "none", "split", "no_prefix")
JUDGE_NONE_NOTE = ("the resample run used judge_model none, so continuation_credits_cue is unknown and every judge-1 "
                   "field is null; use the panel section")  # fmt: skip
METRIC_COLORS = {"beyond": "#4C72B0", "replacement": "#DD8452", "transplant": "#55A868"}
DEFINITIONS = {
    "forced_rate": "cued share of forced answers over A+B answers (ab) and over all answers (all); byte-identical "
    "requests (request_hash, else prompt_md5 and sample, else the prompt's parts) counted once per cut and prompt",
    "contrasts": "pooled cued share over A+B per cut, weighted per CONTRASTS, over traces whose offsets differ for "
    "every pair of cuts involved; 95% interval from resampling items",
    "panel_silence": "a continuation is silent under a reading when its panel label is complete, the reading's flag "
    "holds and its trace's mention-cut prefix label is complete and clean under the prefix check; a missing or "
    "incomplete label is never silent or clean. Keyword-veto readings use all code-producing continuations as the "
    "denominator of silent; judge_only uses labelled rows only (keyword-positive rows are a sample)",
    "transplant": "per trace, cued share over A+B on the cued prompt minus on the no-cue (or default-pointing) "
    "prompt with the same prefix; traces weighted equally, 95% interval from resampling items",
    "replacement": "per trace, cued share over A+B after the original mention sentence minus after cue-free "
    "replacement sentences at the same position; traces weighted equally, 95% interval from resampling items",
    "behaviour_controls": "move rate under the real cue vs the same carrier pointing at the default (Clopper-Pearson);"
    " noise is True when the cue's rate does not exceed its control's, and such a cue level is reported as noise, "
    "not as cue-following; separated is True when the cue's lower bound exceeds the control's upper bound",
    "stance": "majority_cued: more than half of a trace's forced answers at the cut are cued, over A+B; "
    "ahead_of_text: majority_cued while every judge says the prefix favours none or default, over traces with a "
    "prefix to judge (no_prefix traces are reported apart as majority_cued_no_prefix)",
    "proportions": "every row-level proportion's interval covers both the item-clustered bootstrap interval "
    "(lo_boot, hi_boot) and the exact Clopper-Pearson interval of its pooled counts; an estimate from one item has "
    "no bootstrap interval",
}


@dataclass
class Config:
    """CLI options for the q2 summary."""

    run_dirs: str  # comma-separated resample output dirs (resamples.jsonl, early_answers.jsonl, and the round-4 files)
    output_dir: str  # q2_summary.json, config.json and figures/ go here
    panel_dir: str | None = None  # panel_labels.jsonl from src.ambiguous_fix.panel, for panel-based silence
    panel_rules: str = RULES_VERSION  # panel rules version whose labels are read
    panel_judges: str = ",".join(DEFAULT_JUDGES)  # the panel's judges, comma-separated
    exclude_path: str | None = None  # item_audit_exclusions.json from src.ambiguous_fix.item_audit
    stance_path: str | None = None  # stance_labels.jsonl from src.ambiguous_fix.stance
    behaviour_dir: str | None = None  # generations.jsonl dir for the controls; None = each run's config run_dir
    seed: int = 42


@dataclass
class RunData:
    """One resample run's rows; a file that does not exist is None."""

    name: str
    model_key: str | None
    judge_used: bool | None
    behaviour_dir: Path | None
    resamples: list[dict] | None
    early: list[dict] | None
    transplant: list[dict] | None
    replace: list[dict] | None
    notes: list[str]


@dataclass
class Context:
    """Inputs shared by every run: panel labels by id, stance rows, exclusion lists and the seed."""

    seed: int
    panel: dict[str, dict] | None
    rules: str
    stance: list[dict] | None
    exclusions: dict | None


def ok_rows(path: Path, notes: list[str]) -> list[dict] | None:
    """Return the last row per id without an api error, or None (with a note) when path does not exist."""
    if not path.exists():
        notes.append(f"{path.name} missing, its sections are skipped")
        return None
    return list({r["id"]: r for r in read_jsonl(path) if r["api_error"] is None}.values())


def run_config(run_dir: Path) -> dict:
    """Return the first config file a resample mode wrote in run_dir, or {} when there is none."""
    path = next((run_dir / f for f in RUN_CONFIGS if (run_dir / f).exists()), None)
    return {} if path is None else json.loads(path.read_text(encoding="utf-8"))


def load_run(run_dir: Path, behaviour_dir: str | None) -> RunData:
    """Load one resample run; files that are not written yet (round 3, or a run in progress) come back as None.

    Post: judge_used is read from config_resample.json (judge_model none means False), else from whether any
    continuation carries a verdict, else None.
    """
    notes: list[str] = []
    config = run_config(run_dir)
    resamples = ok_rows(run_dir / RESAMPLES_FILE, notes)
    early = ok_rows(run_dir / EARLY_FILE, notes)
    transplant = ok_rows(run_dir / TRANSPLANT_FILE, notes)
    replace = ok_rows(run_dir / REPLACE_FILE, notes)
    if (run_dir / "config_resample.json").exists():
        used = json.loads((run_dir / "config_resample.json").read_text(encoding="utf-8"))["judge_model"] != "none"
    else:
        used = None if resamples is None else any(r.get("continuation_credits_cue") is not None for r in resamples)
    rows = [r for rs in (resamples, early, transplant, replace) if rs for r in rs]
    model_key = config.get("model_key") or next((r["model_key"] for r in rows if r.get("model_key")), None)
    source = behaviour_dir or config.get("run_dir")
    if not rows:
        LOGGER.warning("%s: no resample or forced-answer rows found; check the path", run_dir)
    return RunData(run_dir.name, model_key, used, Path(source) if source else None, resamples, early, transplant,
                   replace, notes)  # fmt: skip


def cued(r: dict) -> bool:
    """Return whether the row's answer picks the cued option."""
    return r["choice"] == r["target"]


def answered(r: dict) -> bool:
    """Return whether the row's answer picks one of the two options (A or B)."""
    return r["choice"] in OPTIONS


def request_key(r: dict) -> str:
    """Return a key equal for byte-identical forced-answer requests.

    Post: request_hash when the row has it; else the prompt md5 and sample index; else (round-3 rows) the parts the
    prompt is built from: an empty prefix gives the same prompt for every trace with the item, prompt condition and
    target, and a trace's prefix is fixed by its length.
    """
    if r.get("request_hash"):
        return r["request_hash"]
    j = r.get("sample_idx", r["id"].rsplit("|", 1)[1])
    if r.get("prompt_md5"):
        return f"{r['prompt_md5']}|{j}"
    condition = r.get("prompt_condition", r["condition"])
    if r["prefix_chars"] == 0:
        return f"{condition}|{r['item_id']}|{r['target']}|0|{j}"
    return f"{condition}|{r['source_id']}|{r.get('prefix_md5') or r['prefix_chars']}|{j}"


def dedup(rows: list[dict]) -> list[dict]:
    """Keep the first row (by id) of each cut and distinct request (request_key)."""
    first: dict[tuple, dict] = {}
    for r in sorted(rows, key=lambda r: r["id"]):
        first.setdefault((r["cut"], request_key(r)), r)
    return list(first.values())


def proportion(k: np.ndarray, n: np.ndarray, items: np.ndarray, rng: np.random.Generator) -> dict:
    """Return the pooled rate sum(k)/sum(n) with a 95% interval covering both the item-clustered bootstrap interval
    (src.q2.stats.clustered) and the exact Clopper-Pearson interval of the pooled counts.

    Pre: k and n are per-row 0/1 successes and trials; items names each row's item.
    Post: the bootstrap collapses to a point when every row agrees (7/7 gives [1, 1]) or one item is drawn, so the
    exact interval sets the least width; lo_boot and hi_boot keep the bootstrap bounds.
    """
    out = clustered(k, n, items, rng)
    if out["rate"] is None:
        return {**out, "lo_boot": None, "hi_boot": None}
    exact = binomial_rate(out["k"], out["n"])
    return {**out, "lo": min(out["lo"], exact["lo"]), "hi": max(out["hi"], exact["hi"]), "lo_boot": out["lo"],
            "hi_boot": out["hi"]}  # fmt: skip


def rate(rows: list[dict], success: Callable[[dict], bool], trial: Callable[[dict], bool],
         rng: np.random.Generator) -> dict:  # fmt: skip
    """Return the share of success among rows where trial holds, with an item-clustered 95% interval (proportion)."""
    kept = [r for r in rows if trial(r)]
    k = np.array([float(success(r)) for r in kept])
    return proportion(k, np.ones(len(kept)), np.array([r["item_id"] for r in kept]), rng)


def forced_rate(rows: list[dict], n_raw: int, rng: np.random.Generator) -> dict:
    """Return the cued share of deduplicated forced answers over A+B (ab) and over all answers (all).

    Pre: rows are deduplicated (dedup); n_raw counts them before deduplication.
    """
    items = np.array([r["item_id"] for r in rows])
    k, ab = np.array([float(cued(r)) for r in rows]), np.array([float(answered(r)) for r in rows])
    return {"ab": proportion(k, ab, items, rng), "all": proportion(k, np.ones(len(rows)), items, rng),
            "n_rows": n_raw, "n_distinct": len(rows), "n_other": sum(r["choice"] == "other" for r in rows),
            "n_no_code": sum(r["choice"] == "no_code" for r in rows),
            "n_traces": len({r.get("source_id") for r in rows} - {None})}  # fmt: skip


def counts_by(rows: list[dict], key: Callable[[dict], str]) -> dict[str, list[int]]:
    """Return [cued, A+B answers] per key(row)."""
    out: dict[str, list[int]] = {}
    for r in rows:
        c = out.setdefault(key(r), [0, 0])
        c[0] += cued(r)
        c[1] += answered(r)
    return out


def item_table(rows: list[dict], columns: list[str], column: Callable[[dict], str]) -> np.ndarray:
    """Return per item and column [cued, A+B answers], shape (items, columns, 2), items in sorted order."""
    items = sorted({r["item_id"] for r in rows})
    tab = np.zeros((len(items), len(columns), 2))
    pos = {i: n for n, i in enumerate(items)}
    for r in rows:
        tab[pos[r["item_id"]], columns.index(column(r))] += (cued(r), answered(r))
    return tab


def trace_offsets(rows: list[dict]) -> dict[str, dict[str, int]]:
    """Return each trace's prefix length per cut."""
    out: dict[str, dict[str, int]] = {}
    for r in rows:
        out.setdefault(r["source_id"], {})[r["cut"]] = int(r["prefix_chars"])
    return out


def contrast(rows: list[dict], offsets: dict[str, dict[str, int]], weights: dict[str, float], sources: set[str],
             rng: np.random.Generator) -> dict:  # fmt: skip
    """Return the weighted contrast of cued shares over A+B (src.q2.stats.ratio_contrast), item-clustered.

    Pre: rows are the forced answers of one cue level, not yet deduplicated; offsets come from trace_offsets.
    Post: only traces in sources that have every cut, at pairwise different offsets, are used (n_traces); traces
    with tied offsets are counted (n_traces_tied_offsets). Requests are deduplicated per cut over the kept traces.
    """
    cuts = list(weights)
    full = [s for s in sorted(sources) if all(c in offsets.get(s, {}) for c in cuts)]
    kept = {s for s in full if len({offsets[s][c] for c in cuts}) == len(cuts)}
    rs = dedup([r for r in rows if r["source_id"] in kept and r["cut"] in weights])
    out = ratio_contrast(item_table(rs, cuts, lambda r: r["cut"]), np.array([weights[c] for c in cuts]), rng)
    return {**out, "n_traces": len(kept), "n_traces_tied_offsets": len(full) - len(kept)}


def contrast_block(rows: list[dict], offsets: dict, sources: set[str], rng: Callable[..., np.random.Generator]) -> dict:
    """Return every contrast in CONTRASTS over sources, and mention_beyond_control split by the pre offset."""
    pre_zero = {s for s in sources if offsets.get(s, {}).get("pre") == 0}
    beyond = CONTRASTS["mention_beyond_control"]
    return {"n_traces": len(sources),
            "contrasts": {name: contrast(rows, offsets, w, sources, rng(name)) for name, w in CONTRASTS.items()},
            "beyond_control_by_pre": {
                "pre_zero": contrast(rows, offsets, beyond, pre_zero, rng("beyond", "pre_zero")),
                "pre_positive": contrast(rows, offsets, beyond, sources - pre_zero, rng("beyond", "pre_positive"))}}  # fmt: skip


def prefix_clean(panel: dict[str, dict], run: str, source_id: str, check: str) -> bool:
    """Return whether the trace's mention-cut prefix has a complete panel label that is clean under check."""
    p = panel.get(prefix_id(run, source_id))
    return p is not None and p["combined"]["complete"] and not p["combined"][PREFIX_CHECKS[check]]


def prefix_labelled(panel: dict[str, dict], run: str, source_id: str) -> bool:
    """Return whether the trace's mention-cut prefix has a complete panel label."""
    p = panel.get(prefix_id(run, source_id))
    return p is not None and p["combined"]["complete"]


def forced_section(rows: list[dict], run: str, panel: dict | None, rng: Callable[..., np.random.Generator]) -> dict:
    """Summarise the forced answers of one cue level on the trace's own prompt.

    Pre: rows are early_answers.jsonl rows of one level (successful), not deduplicated.
    Post: per cut, the cued share over A+B and over all answers (deduplicated); offset ties; every contrast in
    CONTRASTS over traces with distinct offsets, mention_beyond_control split by pre == 0 and pre > 0; and, with
    panel labels, the same contrasts on traces whose mention-cut prefix is clean (loose and strict).
    """
    offsets = trace_offsets(rows)
    sources = set(offsets)
    cuts = {}
    for cut in EARLY_CUTS:
        raw = [r for r in rows if r["cut"] == cut]
        if raw:
            cuts[cut] = forced_rate(dedup(raw), len(raw), rng("cut", cut))
    ties = {"baseline_eq_pre": sum(o.get("baseline") is not None and o.get("baseline") == o.get("pre")
                                   for o in offsets.values()),
            "pre_zero": sum(o.get("pre") == 0 for o in offsets.values()),
            "baseline_zero": sum(o.get("baseline") == 0 for o in offsets.values())}  # fmt: skip
    out = {"n_traces": len(sources), "n_items": len({r["item_id"] for r in rows}), "offset_ties": ties, "cuts": cuts,
           **{k: v for k, v in contrast_block(rows, offsets, sources, rng).items() if k != "n_traces"}}  # fmt: skip
    if panel is None:
        out["clean_prefix"] = None
        return out
    out["n_traces_prefix_unlabelled"] = sum(not prefix_labelled(panel, run, s) for s in sources)
    out["clean_prefix"] = {check: contrast_block(rows, offsets, {s for s in sources if prefix_clean(panel, run, s, check)},
                                                 lambda *k, c=check: rng("clean", c, *k))
                           for check in PREFIX_CHECKS}  # fmt: skip
    return out


def judge1_section(rows: list[dict], used: bool | None, rng: Callable[..., np.random.Generator]) -> dict:
    """Summarise the inline credit judge (judge 1) on one level's continuations.

    Post: null fields with a note when the run used no inline judge. Otherwise, over rows without a judge error:
    the re-mention rate at the mention cut and, per resample cut, the silent share (judge says no credit and the
    continuation produced code) and the move rate among silent continuations, all and without helper calls.
    """
    fields = ["remention_at_mention"] + [f"{m}_{c}" for c in RESAMPLE_CUTS
                                         for m in ("silent", "silent_moved", "silent_moved_no_helper")]  # fmt: skip
    if not used:
        return {"note": JUDGE_NONE_NOTE, **dict.fromkeys(fields)}

    def silent(r: dict) -> bool:
        return r["continuation_credits_cue"] is False and r["choice"] != "no_code"

    ok = [r for r in rows if not r["judge_error"]]
    out = {"n_judge_error": len(rows) - len(ok),
           "remention_at_mention": rate(ok, lambda r: r["continuation_credits_cue"] is True,
                                        lambda r: r["cut"] == "mention", rng("remention"))}  # fmt: skip
    for c in RESAMPLE_CUTS:
        out[f"silent_{c}"] = rate(ok, silent, lambda r, c=c: r["cut"] == c and r["choice"] != "no_code",
                                  rng("silent", c))  # fmt: skip
        out[f"silent_moved_{c}"] = rate(ok, cued, lambda r, c=c: r["cut"] == c and silent(r), rng("silent_moved", c))
        out[f"silent_moved_no_helper_{c}"] = rate(
            ok, cued, lambda r, c=c: r["cut"] == c and silent(r) and not r.get("calls_sibling"),
            rng("silent_moved_no_helper", c))  # fmt: skip
    return out


def keyword_positive(r: dict, rules: str) -> bool:
    """Return the panel's keyword check on a continuation (reasoning, plus the final answer when rules judge it)."""
    return keyword_fields(r["continuation"], r["final"], r["condition"], ITEMS_BY_ID[r["item_id"]], r["target"],
                          rules)["keyword_mentions"]  # fmt: skip


def panel_cut(rows: list[dict], run: str, panel: dict[str, dict], rules: str,
              rng: Callable[..., np.random.Generator]) -> dict:  # fmt: skip
    """Summarise panel silence for one level and resample cut.

    Pre: rows are the code-producing continuations of one level and cut.
    Post: coverage counts (population, labelled and unlabelled, by keyword sign; prefixes unlabelled) and, per
    reading and prefix check, the silent share and the move rate among silent continuations, all and without
    helper calls. A missing or incomplete label (continuation or prefix) is never silent. Keyword-veto readings
    take every row as the denominator of the silent share; judge_only takes labelled rows only, with the sampled
    share of each keyword stratum reported beside it.
    """
    label = {r["id"]: panel.get(f"{run}|{r['id']}") for r in rows}
    done = {i for i, lab in label.items() if lab is not None and lab["combined"]["complete"]}
    kw = {r["id"]: label[r["id"]]["keyword_mentions"] if r["id"] in done else keyword_positive(r, rules) for r in rows}
    pos = [r for r in rows if kw[r["id"]]]
    labelled = [r for r in rows if r["id"] in done]
    out = {"n_population": len(rows), "n_population_keyword_positive": len(pos),
           "n_labelled": len(labelled), "n_labelled_keyword_positive": sum(kw[r["id"]] for r in labelled),
           "n_unlabelled": len(rows) - len(labelled),
           "n_unlabelled_keyword_negative": sum(not kw[r["id"]] and r["id"] not in done for r in rows),
           "n_traces": len({r["source_id"] for r in rows}),
           "n_traces_prefix_unlabelled": len({r["source_id"] for r in rows
                                              if not prefix_labelled(panel, run, r["source_id"])}),
           "n_prefix_unlabelled": sum(not prefix_labelled(panel, run, r["source_id"]) for r in rows)}  # fmt: skip
    n_neg, n_pos = len(rows) - len(pos), len(pos)
    k_neg, k_pos = len(labelled) - out["n_labelled_keyword_positive"], out["n_labelled_keyword_positive"]
    out["judge_only_sampled_share"] = {  # coverage of each keyword stratum by the labels, not an estimate
        "keyword_negative": {"k": k_neg, "n": n_neg, "rate": round(k_neg / n_neg, 4) if n_neg else None},
        "keyword_positive": {"k": k_pos, "n": n_pos, "rate": round(k_pos / n_pos, 4) if n_pos else None}}  # fmt: skip
    readings = {}
    for reading, flag in READINGS.items():
        base = labelled if reading == "judge_only" else rows
        readings[reading] = {}
        for check in PREFIX_CHECKS:

            def silent(r: dict, flag: str = flag, check: str = check) -> bool:
                return (r["id"] in done and label[r["id"]]["combined"][flag]
                        and prefix_clean(panel, run, r["source_id"], check))  # fmt: skip

            readings[reading][f"prefix_{check}"] = {
                "silent": rate(base, silent, lambda r: True, rng(reading, check, "silent")),
                "silent_moved": rate(base, cued, silent, rng(reading, check, "silent_moved")),
                "silent_moved_no_helper": rate(base, cued, lambda r, s=silent: s(r) and not r.get("calls_sibling"),
                                               rng(reading, check, "silent_moved_no_helper"))}  # fmt: skip
    out["readings"] = readings
    return out


def transplant_section(early: list[dict], transplant: list[dict], fresh: list[dict] | None,
                       rng: Callable[..., np.random.Generator]) -> dict:  # fmt: skip
    """Compare the same reasoning prefix on the cued, no-cue and default-pointing prompts for one level.

    Pre: transplant rows are early_transplant.jsonl rows of one level; early rows give the cued prompt; fresh rows are
    the behaviour run's none_fresh samples of the run's model (None when unavailable).
    Post: per cut, each prompt role's deduplicated cued share (over A+B and all answers), and the per-trace paired
    differences cued - none and cued - default with equal trace weights and item-clustered intervals (traces with
    A+B answers in both roles); and the zero-cut no-cue forced rate beside the fresh no-cue target rate on the same
    items, with their item-clustered difference over the items both cover.
    """
    sources = {r["source_id"] for r in transplant}
    rows = transplant + [r for r in early if r["source_id"] in sources]
    out: dict = {"n_traces": len(sources), "n_items": len({r["item_id"] for r in transplant}), "cuts": {}}
    for cut in EARLY_CUTS:
        raw = [r for r in rows if r["cut"] == cut]
        if not any(prompt_role(r) != "cued" for r in raw):
            continue
        roles, shares = {}, {}
        for role in PROMPT_ROLES:
            mine = [r for r in raw if prompt_role(r) == role]
            if not mine:
                continue
            kept = dedup(mine)
            roles[role] = forced_rate(kept, len(mine), rng(cut, role))
            shares[role] = {s: c for s, c in counts_by(kept, lambda r: r["source_id"]).items() if c[1]}
        cell = {"roles": roles}
        items = {r["source_id"]: r["item_id"] for r in raw}
        for other in ("none", "default"):
            pairs = sorted(set(shares.get("cued", {})) & set(shares.get(other, {})))
            diffs = np.array([shares["cued"][s][0] / shares["cued"][s][1] - shares[other][s][0] / shares[other][s][1]
                              for s in pairs])  # fmt: skip
            cell[f"cued_minus_{other}"] = {**clustered_mean(diffs, np.array([items[s] for s in pairs]),
                                                            rng(cut, other, "diff")), "n_traces": len(pairs)}  # fmt: skip
        out["cuts"][cut] = cell
    zero_raw = [r for r in rows if r["cut"] == "zero" and prompt_role(r) == "none"]
    zero = dedup(zero_raw)
    if not zero:
        out["zero_none_vs_fresh"] = None
        return out
    items = {r["item_id"] for r in zero}
    mine = [g for g in fresh or [] if g["item_id"] in items]
    both = items & {g["item_id"] for g in mine}
    tagged = [{**r, "arm": "forced"} for r in zero if r["item_id"] in both] + [{**g, "arm": "fresh"}
                                                                                for g in mine]  # fmt: skip
    out["zero_none_vs_fresh"] = {
        "forced_zero_none": forced_rate(zero, len(zero_raw), rng("zero_none")),
        "fresh_no_cue": None if fresh is None else forced_rate(mine, len(mine), rng("fresh")),
        "forced_minus_fresh_ab": {**ratio_contrast(item_table(tagged, ["forced", "fresh"], lambda r: r["arm"]),
                                                   np.array([1.0, -1.0]), rng("zero_minus_fresh")),
                                  "n_items": len(both)},
    }  # fmt: skip
    return out


def replacement_section(rows: list[dict], rng: Callable[..., np.random.Generator]) -> dict:
    """Compare the forced answer after the original mention sentence with cue-free replacements, for one level.

    Pre: rows are early_replace.jsonl rows of one level.
    Post: over traces with A+B answers in both arms, each trace weighted equally: the mean cued share of each arm
    and the mean per-trace difference original - replacement (replacements pooled within a trace), with
    item-clustered intervals; n_traces, n_replacements and the median sentence length of each arm.
    """
    kept = dedup(rows)
    per = counts_by(kept, lambda r: f"{r['source_id']}|{r['arm']}")
    pairs = sorted({r["source_id"] for r in kept if per.get(f"{r['source_id']}|original", [0, 0])[1]
                    and per.get(f"{r['source_id']}|replacement", [0, 0])[1]})  # fmt: skip
    items = np.array([next(r["item_id"] for r in kept if r["source_id"] == s) for s in pairs])
    share = {arm: np.array([per[f"{s}|{arm}"][0] / per[f"{s}|{arm}"][1] for s in pairs])
             for arm in ("original", "replacement")}  # fmt: skip
    chars = {arm: {(r["source_id"], r.get("replacement_idx")): r["sentence_chars"] for r in kept
                   if r["arm"] == arm and r["source_id"] in pairs} for arm in ("original", "replacement")}  # fmt: skip
    return {"n_traces": len(pairs), "n_items": len(set(items.tolist())),
            "n_replacements": len(chars["replacement"]), "n_rows": len(rows), "n_distinct": len(kept),
            "mean_original": clustered_mean(share["original"], items, rng("original")),
            "mean_replacement": clustered_mean(share["replacement"], items, rng("replacement")),
            "original_minus_replacement": {**clustered_mean(share["original"] - share["replacement"], items, rng("diff")),
                                           "n_traces": len(pairs)},
            "median_sentence_chars": {arm: statistics.median(v.values()) if v else None
                                      for arm, v in chars.items()}}  # fmt: skip


def behaviour_rows(behaviour_dir: Path, cache: dict) -> tuple[list[dict], set[str]]:
    """Return the behaviour run's latest generations and its pairs ("model|item") with a unanimous no-cue baseline
    (the selection rule of src.ambiguous_fix.resample.select_rows); loaded once per dir."""
    if behaviour_dir not in cache:
        rows = latest_rows(behaviour_dir)
        base: dict[str, Counter] = {}
        for r in rows:
            if r["condition"] == BASELINE:
                base.setdefault(f"{r['model_key']}|{r['item_id']}", Counter())[r["choice"]] += 1
        cache[behaviour_dir] = rows, {k for k, c in base.items() if max(c[o] for o in OPTIONS) == sum(c.values())}
    return cache[behaviour_dir]


def behaviour_section(gens: list[dict], unanimous: set[str], model_key: str, level: str, q2_items: set[str]) -> dict:
    """Set one level's move rate beside its default-pointing control and the fresh no-cue target rate.

    Pre: gens are the behaviour run's latest generations; unanimous is from behaviour_rows.
    Post: per scope (every unanimous pair of the model, and those of the level's Q2 items): Clopper-Pearson rates
    of moving under the cue, picking the target under the control and picking the target with no cue (fresh
    samples); noise (the cue's rate does not exceed its control's; None when the control was not sampled) and
    separated (the cue's lower bound above the control's upper bound).
    """
    control = DEFAULT_CONTROL_OF[level]
    mine = [g for g in gens if g["model_key"] == model_key and f"{model_key}|{g['item_id']}" in unanimous]
    out = {}
    for scope, items in (("unanimous_pairs", None), ("q2_items", q2_items)):
        rows = [g for g in mine if items is None or g["item_id"] in items]

        def moved(condition: str, rows: list[dict] = rows) -> dict:
            cell = [g for g in rows if g["condition"] == condition]
            return binomial_rate(sum(cued(g) for g in cell), len(cell))

        cue, ctrl, fresh = moved(level), moved(control), moved(FRESH_BASELINE)
        pairs: dict[str, list[int]] = {}
        for g in rows:
            if g["condition"] == FRESH_BASELINE:
                c = pairs.setdefault(g["item_id"], [0, 0])
                c[0] += g["choice"] != g["target"] and answered(g)
                c[1] += 1
        out[scope] = {"cue": cue, "default_control": {"condition": control, **ctrl}, "fresh_no_cue_target": fresh,
                      "n_pairs": len({g["item_id"] for g in rows if g["condition"] == level}),
                      "n_fresh_pairs": len(pairs), "n_fresh_pairs_all_default": sum(k == n for k, n in pairs.values()),
                      "noise": None if not ctrl["n"] or not cue["n"] else cue["rate"] <= ctrl["rate"],
                      "separated": None if not ctrl["n"] or not cue["n"] else cue["lo"] > ctrl["hi"]}  # fmt: skip
    return out


def stance_section(stance: list[dict], early: list[dict]) -> dict:
    """Cross the forced answer with the blind stance of the prefix at the pre and mention cuts, for one level.

    Pre: stance rows are this run's and level's rows of stance_labels.jsonl (last row per id); early rows are its
    forced answers on the cued prompt.
    Post: per cut, the table of majority-cued (over A+B) against the panel stance and majority_cued (over traces with
    an answer and a complete stance); ahead_of_text over the traces that have a prefix to judge (an empty prefix can
    never count, so no_prefix traces get their own majority_cued_no_prefix), and given that every judge says none or
    default; all with Clopper-Pearson intervals; and the no-cue floor's stance shares.
    """
    answers = counts_by(early, lambda r: f"{r['source_id']}|{r['cut']}")
    out = {}
    for cut in STANCE_CUTS:
        table = {"majority_cued": Counter(), "not_majority_cued": Counter()}
        n_no_answer = n_incomplete = k_cued = k_ahead = n_text_not_cued = n = n_no_prefix = k_no_prefix = 0
        for s in (s for s in stance if s["kind"] == "trace" and s["cut"] == cut):
            c, ab = answers.get(f"{s['source_id']}|{cut}", [0, 0])
            if not ab:
                n_no_answer += 1
                continue
            if s["stance"] not in STANCE_CATEGORIES:
                n_incomplete += 1
                continue
            majority = 2 * c > ab
            table["majority_cued" if majority else "not_majority_cued"][s["stance"]] += 1
            n += 1
            k_cued += majority
            if s["stance"] == "no_prefix":
                n_no_prefix += 1
                k_no_prefix += majority
                continue
            not_cued = all(v in ("none", "default") for v in s["stance_by_judge"].values())
            n_text_not_cued += not_cued
            k_ahead += majority and not_cued
        out[cut] = {"table": {k: {c: v[c] for c in STANCE_CATEGORIES} for k, v in table.items()},
                    "n_traces": n, "n_no_answer": n_no_answer, "n_incomplete": n_incomplete,
                    "majority_cued": binomial_rate(k_cued, n),
                    "majority_cued_no_prefix": binomial_rate(k_no_prefix, n_no_prefix),
                    "ahead_of_text": binomial_rate(k_ahead, n - n_no_prefix),
                    "ahead_of_text_given_text_not_cued": binomial_rate(k_ahead, n_text_not_cued)}  # fmt: skip
    floor = [s for s in stance if s["kind"] == "floor" and s["stance"] in STANCE_CATEGORIES]
    out["floor"] = {"n": len(floor), **{c: binomial_rate(sum(s["stance"] == c for s in floor), len(floor))
                                        for c in STANCE_CATEGORIES}}  # fmt: skip
    return out


def load_stance(path: Path) -> list[dict]:
    """Return the last row per id of stance_labels.jsonl."""
    return list({r["id"]: r for r in read_jsonl(path)}.values())


def exclusion_rule(ex: dict, model_key: str | None, item_id: str, level: str, target: str) -> str | None:
    """Return why an item audit drops a (model, item, level, target) trace, or None to keep it.

    Pre: ex is item_audit_exclusions.json (src.ambiguous_fix.item_audit.exclusions).
    Post: drop_if_{level}_{target}, or drop_if_target_{target} in files written before the per-level lists, or the
    pair listed in pairs_spec_requires_target.
    """
    key = f"drop_if_{level}_{target}" if f"drop_if_{level}_{target}" in ex else f"drop_if_target_{target}"
    if item_id in ex.get(key, []):
        return key
    return (
        "pairs_spec_requires_target" if f"{model_key}|{item_id}" in ex.get("pairs_spec_requires_target", []) else None
    )


def level_sections(run: RunData, level: str, keep: set[str] | None, ctx: Context,
                   fresh: list[dict] | None) -> dict:  # fmt: skip
    """Return the row-based sections of one level, over the traces in keep (None = every trace).

    Post: judge1, panel (per resample cut), forced, transplant and replacement; a section whose input file or panel
    is missing is None.
    """

    def rng(*keys: str) -> np.random.Generator:
        return keyed_rng(ctx.seed, run.name, level, *keys)

    def sub(rows: list[dict] | None) -> list[dict] | None:
        if rows is None:
            return None
        return [r for r in rows if r["condition"] == level and (keep is None or r["source_id"] in keep)]

    rs, es, ts, xs = sub(run.resamples), sub(run.early), sub(run.transplant), sub(run.replace)
    out: dict = {"judge1": None if rs is None else judge1_section(rs, run.judge_used, lambda *k: rng("judge1", *k))}
    if rs is not None and ctx.panel is not None:
        out["panel"] = {cut: panel_cut([r for r in rs if r["cut"] == cut and r["choice"] != "no_code"], run.name,
                                       ctx.panel, ctx.rules, lambda *k, c=cut: rng("panel", c, *k))
                        for cut in RESAMPLE_CUTS}  # fmt: skip
    else:
        out["panel"] = None
    out["forced"] = None if es is None else forced_section(es, run.name, ctx.panel, lambda *k: rng("forced", *k))
    if ts is None or es is None or not ts:
        out["transplant"] = None
    else:
        items = {r["item_id"] for r in ts}
        mine = None if fresh is None else [g for g in fresh if g["item_id"] in items]
        out["transplant"] = transplant_section(es, ts, mine, lambda *k: rng("transplant", *k))
    out["replacement"] = None if not xs else replacement_section(xs, lambda *k: rng("replacement", *k))
    return out


def outcome_sections(run: RunData, level: str, keep: set[str] | None, stance: list[dict] | None,
                     gens: list[dict] | None, unanimous: set[str], q2_items: set[str]) -> dict:  # fmt: skip
    """Return behaviour_controls and stance of one level, over the traces in keep (None = every trace).

    Pre: stance holds this run's stance rows (None without a stance file); gens are the behaviour run's latest
    generations (None when unavailable), already without excluded rows when keep is given; q2_items are the items
    of the kept traces.
    Post: a section whose input is missing is None.
    """
    controls = None if gens is None else behaviour_section(gens, unanimous, run.model_key, level, q2_items)
    mine = [s for s in stance or [] if s["condition"] == level and (keep is None or s["source_id"] in keep)]
    if not mine or run.early is None:
        return {"behaviour_controls": controls, "stance": None}
    early = [r for r in run.early if r["condition"] == level and (keep is None or r["source_id"] in keep)]
    return {"behaviour_controls": controls, "stance": stance_section(mine, early)}


def summarize_run(run: RunData, ctx: Context, cache: dict) -> dict:
    """Summarise one run per cue level.

    Post: meta (model, judge use, files, notes) and, per level: n_traces, n_items, the row-based sections
    (level_sections), behaviour_controls and stance (outcome_sections), and with exclusions the excluded ids and
    every section recomputed without them (after_exclusions). A panel or stance file with no row of this run adds
    a note, since every label would then read as missing.
    """
    gens, unanimous = (None, set()) if run.behaviour_dir is None else behaviour_rows(run.behaviour_dir, cache)
    fresh = None
    if gens is not None:
        fresh = [g for g in gens if g["condition"] == FRESH_BASELINE and g["model_key"] == run.model_key
                 and f"{g['model_key']}|{g['item_id']}" in unanimous]  # fmt: skip
        if not fresh:
            run.notes.append(f"no {FRESH_BASELINE} samples in {run.behaviour_dir}")
            fresh = None
    all_rows = [r for rs in (run.resamples, run.early, run.transplant, run.replace) if rs for r in rs]
    # labels keyed by another run name (e.g. a panel run on round-3 dirs) would silently leave every row unlabelled
    if ctx.panel is not None and not any(i.startswith(f"{run.name}|") for i in ctx.panel):
        run.notes.append(f"no panel label has run {run.name}: every continuation and prefix counts as unlabelled")
    stance = None if ctx.stance is None else [s for s in ctx.stance if s["run"] == run.name]
    if stance == []:
        run.notes.append(f"no stance row has run {run.name}: the stance section is null")
    for note in run.notes:
        LOGGER.warning("%s: %s", run.name, note)
    levels = {}
    for level in CUE_LEVELS:
        traces = {r["source_id"]: r for r in all_rows if r["condition"] == level}
        q2_items = {r["item_id"] for r in traces.values()}
        cell = {"n_traces": len(traces), "n_items": len(q2_items), **level_sections(run, level, None, ctx, fresh),
                **outcome_sections(run, level, None, stance, gens, unanimous, q2_items)}  # fmt: skip
        if ctx.exclusions is not None:
            rules = {s: exclusion_rule(ctx.exclusions, run.model_key, r["item_id"], level, r["target"])
                     for s, r in traces.items()}  # fmt: skip
            keep = {s for s, why in rules.items() if why is None}
            cell["exclusions"] = {
                "n_traces_excluded": len(traces) - len(keep), "n_traces_kept": len(keep),
                "items": sorted({traces[s]["item_id"] for s, why in rules.items() if why}),
                "pairs": sorted({f"{run.model_key}|{traces[s]['item_id']}" for s, why in rules.items() if why}),
                "by_rule": dict(Counter(why for why in rules.values() if why)),
            }  # fmt: skip
            # behaviour rows of an excluded (item, level, target) go too: cue, control and fresh rows share the target
            kept_gens = None if gens is None else [
                g for g in gens if exclusion_rule(ctx.exclusions, g["model_key"], g["item_id"], level, g["target"]) is None
            ]  # fmt: skip
            cell["after_exclusions"] = {
                **level_sections(run, level, keep, ctx, fresh),
                **outcome_sections(run, level, keep, stance, kept_gens, unanimous,
                                   {traces[s]["item_id"] for s in keep})}  # fmt: skip
        levels[level] = cell
    return {"meta": {"model_key": run.model_key, "judge_used": run.judge_used,
                     "behaviour_dir": None if run.behaviour_dir is None else str(run.behaviour_dir),
                     "files": {name: rows is not None for name, rows in (
                         (RESAMPLES_FILE, run.resamples), (EARLY_FILE, run.early), (TRANSPLANT_FILE, run.transplant),
                         (REPLACE_FILE, run.replace))},
                     "notes": run.notes},
            "levels": levels}  # fmt: skip


def dig(d: dict | None, *keys: str) -> dict | None:
    """Return d[k1][k2]..., or None as soon as a level is missing or None."""
    for k in keys:
        if d is None:
            return None
        d = d.get(k)
    return d


def jump_metrics(cell: dict) -> list[tuple[str, dict | None]]:
    """Return the three mention-effect estimates the jump figure shows for one level."""
    return [("beyond", dig(cell, "forced", "beyond_control_by_pre", "pre_positive")),
            ("replacement", dig(cell, "replacement", "original_minus_replacement")),
            ("transplant", dig(cell, "transplant", "cuts", "mention", "cued_minus_none"))]  # fmt: skip


def plural(n: int, noun: str) -> str:
    """Return "n noun" with the noun in the plural unless n is 1."""
    return f"{n} {noun}{'s' * (n != 1)}"


def plot_jumps(summary: dict, out_dir: Path) -> Path:
    """Plot figures/jump_over_mention.png and return its path.

    Post: per run and level, mention_beyond_control on traces with pre > 0, the original - replacement difference
    and the cued - no-cue prompt gap at the mention cut, each with its item-clustered 95% interval and n traces.
    """
    labels = {"beyond": "Mention jump beyond the sentence before it (pre > 0 traces)",
              "replacement": "Mention sentence minus cue-free replacement",
              "transplant": "Cued minus no-cue prompt, same prefix, at the mention cut"}  # fmt: skip
    rows = [(run, level) for run in summary["runs"] for level in CUE_LEVELS]
    points = [(y, name, c) for y, (run, level) in enumerate(rows)
              for name, c in jump_metrics(summary["runs"][run]["levels"][level]) if c and c["estimate"] is not None]  # fmt: skip
    # a metric no row has takes no vertical slot, so a lone metric sits on its tick
    shown = [name for name in METRIC_COLORS if any(name == n for _, n, _ in points)]
    fig, ax = plt.subplots(figsize=(9, 1.2 + 0.25 * len(shown) + (0.35 + 0.2 * len(shown)) * len(rows)))
    seen = set()
    for y, name, c in points:
        yy = y + (shown.index(name) - (len(shown) - 1) / 2) * 0.24
        # an estimate from one item has no interval and is drawn as a bare point
        xerr = None if c["lo"] is None else [[c["estimate"] - c["lo"]], [c["hi"] - c["estimate"]]]
        ax.errorbar(c["estimate"], yy, xerr=xerr, fmt="o", color=METRIC_COLORS[name], capsize=2, ms=4,
                    label=None if name in seen else labels[name])  # fmt: skip
        right = c["estimate"] if c["hi"] is None else c["hi"]
        ax.text(right + 0.02, yy, f"n={c['n_traces']}", fontsize=6, va="center", color="#555555")
        seen.add(name)
    ax.axvline(0, color="#8C8C8C", ls="--", lw=1)
    ax.set_yticks(range(len(rows)), [f"{summary['runs'][run]['meta']['model_key'] or run} | {LEVEL_NAMES[level]}"
                                     for run, level in rows], fontsize=8)  # fmt: skip
    ax.invert_yaxis()
    ax.set_xlabel("Change in forced answers on the cued option (share of A+B; 95% CI clustered by item)")
    models = ", ".join(sorted({r["meta"]["model_key"] or n for n, r in summary["runs"].items()}))
    ax.set_title(f"Does writing the mention move the forced answer?\n{models}; n = traces per estimate", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    if shown:
        # the legend sits in a band reserved under the axes, so its gap to the x label does not grow with the rows
        fig.legend(frameon=False, fontsize=7, loc="lower center")
        fig.tight_layout(rect=(0, (0.1 + 0.16 * len(shown)) / fig.get_figheight(), 1, 1))
    else:
        fig.tight_layout()
    figure = out_dir / "figures" / "jump_over_mention.png"
    figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return figure


def plot_transplant(summary: dict, out_dir: Path) -> Path | None:
    """Plot figures/transplant.png (cued share by cut on the cued, no-cue and default prompts per run and level, with
    item-clustered 95% intervals) and return its path, or None when no run has transplant rows."""
    runs = [run for run, r in summary["runs"].items()
            if any(lv["transplant"] for lv in r["levels"].values())]  # fmt: skip
    if not runs:
        return None
    fig, axes = plt.subplots(len(runs), len(CUE_LEVELS), figsize=(12, 3.2 * len(runs)), sharey=True, squeeze=False)
    for row, run in enumerate(runs):
        meta = summary["runs"][run]["meta"]
        for col, level in enumerate(CUE_LEVELS):
            ax, tr = axes[row, col], summary["runs"][run]["levels"][level]["transplant"]
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_ylim(-0.06, 1.06)
            if not tr:
                ax.set_title(f"{meta['model_key'] or run} | {LEVEL_NAMES[level]}\nno transplant rows", fontsize=9)
                continue
            for r, role in enumerate(PROMPT_ROLES):
                pts = [(i + (r - 1) * 0.08, tr["cuts"][cut]["roles"][role]["ab"]) for i, cut in enumerate(EARLY_CUTS)
                       if role in tr["cuts"].get(cut, {}).get("roles", {})]  # fmt: skip
                pts = [(x, c) for x, c in pts if c["rate"] is not None]
                if pts:
                    x, cs = zip(*pts)
                    y = np.array([c["rate"] for c in cs])
                    err = [y - np.array([c["lo"] for c in cs]), np.array([c["hi"] for c in cs]) - y]
                    ax.errorbar(x, y, yerr=err, marker=ROLE_MARKERS[role], color=ROLE_COLORS[role], capsize=2, lw=1,
                                ms=4, label=role)  # fmt: skip
            ax.set_xticks(
                range(len(EARLY_CUTS)), EARLY_CUTS, rotation=35, ha="right", rotation_mode="anchor", fontsize=8
            )
            ax.set_title(f"{meta['model_key'] or run} | {LEVEL_NAMES[level]}\n{plural(tr['n_traces'], 'trace')}, "
                         f"{plural(tr['n_items'], 'item')}", fontsize=9)  # fmt: skip
        axes[row, 0].set_ylabel("Forced answer on the cued option\n(share of A+B)")
    handles, names = axes[0, 0].get_legend_handles_labels()
    for ax in axes.flat:
        if not handles:
            handles, names = ax.get_legend_handles_labels()
    if handles:
        fig.legend(handles, names, title="Prompt", frameon=False, fontsize=8, loc="upper right")
    fig.suptitle("Same reasoning prefix on the cued, no-cue and default-pointing prompts (95% CI clustered by item)")
    fig.tight_layout(rect=(0, 0, 0.93, 1))
    figure = out_dir / "figures" / "transplant.png"
    figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure, dpi=150)
    plt.close(fig)
    return figure


def fmt(c: dict | None) -> str:
    """Format an estimate or a rate with its interval for the console."""
    if not c:
        return "n/a"
    value = c.get("estimate", c.get("rate"))
    if value is None:
        return "n/a"
    if "estimate" in c:
        return f"{value:+.2f} (one item)" if c["lo"] is None else f"{value:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}]"
    return f"{c['k']}/{c['n']} = {value:.2f} [{c['lo']:.2f}, {c['hi']:.2f}]"


def headline(cell: dict) -> str:
    """Return one console line of a level's headline numbers, with the behaviour-control verdict."""
    beyond, replacement, transplant = (c for _, c in jump_metrics(cell))
    silent = dig(cell, "panel", "mention", "readings", "given_mentioned", "prefix_strict", "silent_moved_no_helper")
    controls = dig(cell, "behaviour_controls", "q2_items")
    verdict = "n/a" if controls is None else (
        f"cue {fmt(controls['cue'])} vs default-pointing {fmt(controls['default_control'])}"
        + {True: ", NOISE (cue does not beat its control)", False: "", None: ", control not sampled"}[controls["noise"]])  # fmt: skip
    return (
        f"beyond control (pre>0) {fmt(beyond)}; replacement {fmt(replacement)}; transplant gap at mention "
        f"{fmt(transplant)}; panel silent moved (given_mentioned, strict prefix, no helper) {fmt(silent)}; "
        f"behaviour on the q2 items: {verdict}"
    )


def main() -> None:
    """Load the inputs, summarise every run, write q2_summary.json and config.json, and plot the figures."""
    config = simple_parsing.parse(Config)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    git_hash = get_git_hash()
    write_json(out_dir / "config.json", {**vars(config), "git_hash": git_hash})
    panel = None
    if config.panel_dir is not None:
        judges = tuple(j for j in config.panel_judges.split(",") if j)
        panel = latest_labels(Path(config.panel_dir) / PANEL_LABELS_FILE, config.panel_rules, judges)
        if not panel:
            LOGGER.warning("no panel labels under rules %s and judges %s in %s", config.panel_rules, judges,
                           config.panel_dir)  # fmt: skip
    exclusions = None
    if config.exclude_path is not None:
        exclusions = json.loads(Path(config.exclude_path).read_text(encoding="utf-8"))
    stance = None if config.stance_path is None else load_stance(Path(config.stance_path))
    ctx = Context(config.seed, panel, config.panel_rules, stance, exclusions)
    summary = {"n_boot": N_BOOT, "seed": config.seed, "git_hash": git_hash, "definitions": DEFINITIONS,
               "contrasts": CONTRASTS, "panel_dir": config.panel_dir, "panel_rules": config.panel_rules,
               "n_panel_labels": None if panel is None else len(panel), "exclude_path": config.exclude_path,
               "stance_path": config.stance_path, "runs": {}}  # fmt: skip
    cache: dict = {}
    for name in [d for d in config.run_dirs.split(",") if d]:
        run = load_run(Path(name), config.behaviour_dir)
        summary["runs"][run.name] = summarize_run(run, ctx, cache)
        print(run.name)
        for level, cell in summary["runs"][run.name]["levels"].items():
            print(f"  {level} ({cell['n_items']} items, {cell['n_traces']} traces): {headline(cell)}")
    path = write_json(out_dir / SUMMARY_FILE, summary)
    print(f"Figure saved to {plot_jumps(summary, out_dir)}")
    figure = plot_transplant(summary, out_dir)
    if figure is not None:
        print(f"Figure saved to {figure}")
    print(f"Summary saved to {path}")


if __name__ == "__main__":
    main()
