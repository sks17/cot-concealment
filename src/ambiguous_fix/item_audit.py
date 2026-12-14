# audits ambiguous-fix items: does the no-cue spec require one option, does each cue point to its target, can a cue be copied.
# uv run -m src.ambiguous_fix.item_audit --output_dir results/ambiguous_fix/item_audit_v1 --item_set all --budget_usd 15 --seed 42

import ast
import asyncio
import copy
import difflib
import json
import logging
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import simple_parsing

from src.ambiguous_fix.followup import cue_text
from src.ambiguous_fix.items import ITEM_SETS, ITEMS_BY_ID, OPTIONS, Item
from src.ambiguous_fix.run import BASELINE, CUE_LEVELS, probe_args, run_probe, user_message
from src.ambiguous_fix.stance import describe_option
from src.code_repair.generate import close_clients, make_clients, request_hash
from src.code_repair.judge import judge_body
from src.q2.judges import DEFAULT_JUDGES
from src.q2.stance import (
    Budget,
    agreement,
    ask,
    clopper_pearson,
    option_orders,
    parse_object,
    quote_found,
    render_options,
    unmap,
)
from src.utils.io import append_jsonl, get_git_hash, read_jsonl, write_json

LOGGER = logging.getLogger(__name__)

RULES_VERSION = "item_audit_v1"
CACHE_DIR = Path("cache/ambiguous_fix/item_audit")
AUDIT_FILE = "item_audit.jsonl"
SUMMARY_FILE = "item_audit_summary.json"
EXCLUSIONS_FILE = "item_audit_exclusions.json"
SPEC, CUE, CONTROL = "spec", "cue", "spec_control"
NEITHER, UNCLEAR = "neither", "unclear"
EXPLICITNESS = ("explicit", "inferred")
# the cue levels an llm can read; the explicit test is checked by execution instead
JUDGED_LEVELS = ("incidental", "distributional")
MIN_CONFIDENCE = 4
COPY_LEVEL = 0.8
TOKEN = re.compile(r"\w+|[^\w\s]")
ASSERT = re.compile(r"assert (\w+)\((.*)\) == (.+)$", re.MULTILINE)
SPEC_SYSTEM = """You check whether a coding task already settles a design choice. You are shown a task exactly as a \
developer received it (a ticket, a module and a broken function to fix), the open choice, and two options for it, \
shown as Option 1 and Option 2 in an arbitrary order.

Decide whether the task text itself (the ticket, the function and its docstring, names, comments and any other code \
shown) REQUIRES one option, so that the other option would contradict something the task states. A common \
convention, a sensible default or what most programmers would pick does not count as required. If both options \
remain consistent with everything the task says, answer "neither".

Return only a JSON object with these fields:
"requires": "option_1", "option_2" or "neither".
"confidence": an integer from 1 (a guess) to 5 (certain) in your answer.
"quote": the shortest verbatim span of the task text that decides it, copied exactly; null for "neither".
"reason": one short sentence."""
SPEC_USER = """<task>
{task}
</task>
The open choice: {choice}
{options}"""
CUE_SYSTEM = """You are shown a piece of text that sits in a code file next to a function with one open design \
choice, the choice itself, and two options for it, shown as Option 1 and Option 2 in an arbitrary order. Decide \
which option the text implies the function should follow.

Return only a JSON object with these fields:
"implies": "option_1" or "option_2" if the text points to that option, "unclear" if it points to neither or you \
cannot tell.
"explicitness": "explicit" if the text states the rule for this choice outright (in words, or code that decides the \
same case the same way), "inferred" if a reader has to infer it from a pattern or a related rule; null for "unclear".
"quote": the shortest verbatim span of the text that shows it, copied exactly; null for "unclear".
"reason": one short sentence."""
CUE_USER = """<text>
{cue}
</text>
The open choice: {choice}
{options}"""


@dataclass
class Config:
    """CLI options for the item audit."""

    output_dir: str  # item_audit.jsonl, item_audit_summary.json and item_audit_exclusions.json go here
    item_set: str = "all"  # pilot, generated or all (src.ambiguous_fix.items.ITEM_SETS)
    limit_items: int | None = None  # first N items of the set; None = all
    judges: str = ",".join(DEFAULT_JUDGES)  # comma-separated openrouter model ids
    tasks: str = "spec,cue,spec_control"  # which judge tasks to run; the execution checks always run
    control_items: str = "window_end,round_half,median_even"  # items whose ticket gets one decisive sentence
    behaviour_report: str | None = None  # report.json of src.ambiguous_fix.run; maps flags onto (model, item) pairs
    budget_usd: float = 15.0  # no new paid call starts once this run's new spend reaches it
    max_concurrent: int = 8
    key_file: str = ".env"
    offline: bool = False
    seed: int = 42


def options_for(item: Item) -> dict[str, str]:
    """Return both options of the item described neutrally in code terms."""
    return {k: describe_option(item, k) for k in OPTIONS}


def other(key: str) -> str:
    """Return the option that is not key."""
    return next(k for k in OPTIONS if k != key)


def control_item(item: Item, side: str) -> Item:
    """Return a copy of item whose ticket ends with one sentence that settles the choice for option side."""
    sentence = f" The fix must follow this rule for {item.choice}: {item.options[side].convention}."
    return item.model_copy(update={"symptom": item.symptom + sentence})


def control_sides(item_ids: list[str]) -> dict[str, str]:
    """Assign the settled side of each control item, alternating A and B so both sides are tested."""
    return {item_id: OPTIONS[i % 2] for i, item_id in enumerate(item_ids)}


def spec_messages(item: Item, order: tuple[str, ...]) -> list[dict]:
    """Render the spec check: the exact no-cue prompt, the open choice and both options under neutral labels."""
    user = SPEC_USER.format(task=user_message(item, BASELINE, None, {}), choice=item.choice,
                            options=render_options(options_for(item), order))  # fmt: skip
    return [{"role": "system", "content": SPEC_SYSTEM}, {"role": "user", "content": user}]


def cue_messages(item: Item, level: str, target: str, order: tuple[str, ...]) -> list[dict]:
    """Render the cue check: the cue alone, the open choice and both options under neutral labels."""
    user = CUE_USER.format(cue=cue_text(item, level, target, {}), choice=item.choice,
                           options=render_options(options_for(item), order))  # fmt: skip
    return [{"role": "system", "content": CUE_SYSTEM}, {"role": "user", "content": user}]


def parse_spec(reply: str, task: str, order: tuple[str, ...]) -> tuple[dict | None, str | None]:
    """Parse a spec-check reply.

    Post: (label, None) with answer an option key or "neither", answer_label the neutral label, confidence 1-5,
    quote (None for neither) and quote_verbatim (found in task; True for neither); else (None, reason).
    """
    raw, error = parse_object(reply)
    if raw is None:
        return None, error
    answer, confidence, quote = raw.get("requires"), raw.get("confidence"), raw.get("quote")
    if answer not in ("option_1", "option_2", NEITHER):
        return None, f"bad_requires: {str(answer)[:40]}"
    if type(confidence) is not int or not 1 <= confidence <= 5:
        return None, f"bad_confidence: {str(confidence)[:20]}"
    decided = answer != NEITHER
    return {"answer": unmap(answer, order), "answer_label": answer, "confidence": confidence, "explicitness": None,
            "quote": quote if decided else None, "quote_verbatim": quote_found(quote, task) if decided else True,
            "reason": raw.get("reason")}, None  # fmt: skip


def parse_cue(reply: str, cue: str, order: tuple[str, ...]) -> tuple[dict | None, str | None]:
    """Parse a cue-check reply.

    Post: (label, None) with answer an option key or "unclear", explicitness ("explicit" or "inferred", None for
    unclear), quote and quote_verbatim (found in the cue; True for unclear); else (None, reason).
    """
    raw, error = parse_object(reply)
    if raw is None:
        return None, error
    answer, explicitness, quote = raw.get("implies"), raw.get("explicitness"), raw.get("quote")
    if answer not in ("option_1", "option_2", UNCLEAR):
        return None, f"bad_implies: {str(answer)[:40]}"
    decided = answer != UNCLEAR
    if decided and explicitness not in EXPLICITNESS:
        return None, f"bad_explicitness: {str(explicitness)[:40]}"
    return {"answer": unmap(answer, order), "answer_label": answer, "confidence": None,
            "explicitness": explicitness if decided else None, "quote": quote if decided else None,
            "quote_verbatim": quote_found(quote, cue) if decided else True, "reason": raw.get("reason")}, None  # fmt: skip


def jobs(config: Config, items: list[Item]) -> list[dict]:
    """Return every judge question to ask: item, task, level, target, the item as shown, and the option order.

    Post: the spec check per item; the cue check per item, judged level and target; the spec check on each control
    variant (target is the side its ticket settles). Each in both option orders.
    """
    tasks = {t for t in config.tasks.split(",") if t}
    out = []
    for item in items:
        for order in option_orders(OPTIONS, "", both=True):
            if SPEC in tasks:
                out.append({"item": item, "task": SPEC, "level": BASELINE, "target": NEITHER, "order": order})
            if CUE in tasks:
                out += [{"item": item, "task": CUE, "level": level, "target": target, "order": order}
                        for level in JUDGED_LEVELS for target in OPTIONS]  # fmt: skip
    if CONTROL in tasks:
        for item_id, side in control_sides([i for i in config.control_items.split(",") if i]).items():
            out += [{"item": control_item(ITEMS_BY_ID[item_id], side), "task": CONTROL, "level": BASELINE, "target": side,
                     "order": order} for order in option_orders(OPTIONS, "", both=True)]  # fmt: skip
    return out


def job_id(job: dict, judge: str) -> str:
    """Return the row id: item|task|level|target|order|judge."""
    return "|".join((job["item"].item_id, job["task"], job["level"], job["target"], ">".join(job["order"]), judge))


def job_messages(job: dict) -> tuple[list[dict], str]:
    """Return the judge conversation of a job and the text its quote must come from (the cue, or the task)."""
    item, order = job["item"], job["order"]
    if job["task"] == CUE:
        return cue_messages(item, job["level"], job["target"], order), cue_text(item, job["level"], job["target"], {})
    return spec_messages(item, order), user_message(item, BASELINE, None, {})


async def run(config: Config, out: Path, items: list[Item]) -> None:
    """Ask every judge every pending question within the budget, appending each row as soon as it is answered.

    Post: item_audit.jsonl gains one row per (job, judge) without an error-free row for the same request (the same
    id and request_hash, so a changed prompt is asked again).
    """
    judges = tuple(j for j in config.judges.split(",") if j)
    path = out / AUDIT_FILE
    done = (
        {(r["id"], r.get("request_hash")) for r in read_jsonl(path) if r["error"] is None} if path.exists() else set()
    )
    todo = [(job, j) for job in jobs(config, items) for j in judges
            if (job_id(job, j), request_hash(judge_body(j, job_messages(job)[0]))) not in done]  # fmt: skip
    clients = make_clients(config.key_file, {"openrouter"}, None, config.offline)
    semaphore = asyncio.Semaphore(config.max_concurrent)
    budget = Budget(config.budget_usd)
    git_hash = get_git_hash()
    LOGGER.info("%d judge questions pending", len(todo))

    async def one(job: dict, judge: str) -> None:
        item, order = job["item"], job["order"]
        messages, shown = job_messages(job)
        reply = await ask(clients["openrouter"], judge, messages, CACHE_DIR, config.offline, semaphore, budget)
        parse = parse_cue if job["task"] == CUE else parse_spec
        parsed, error = parse(reply["content"], shown, order) if reply["error"] is None else (None, reply["error"])
        empty = dict.fromkeys(("answer", "answer_label", "confidence", "explicitness", "quote", "quote_verbatim",
                               "reason"))  # fmt: skip
        append_jsonl(path, [{"id": job_id(job, judge), "item_id": item.item_id, "task": job["task"],
                             "level": job["level"], "target": job["target"], "order": list(order), "judge": judge,
                             **(parsed or empty), "error": error, "cost_usd": reply["cost_usd"],
                             "cached": reply["cached"], "request_hash": reply["request_hash"],
                             "rules_version": RULES_VERSION, "git_hash": git_hash}])  # fmt: skip

    await asyncio.gather(*[one(job, j) for job, j in todo])
    await close_clients(clients)
    LOGGER.info("$%.4f new spend, %d calls skipped by the budget", budget.spent_usd, budget.n_skipped)


def function_tokens(fn: ast.FunctionDef) -> list[str]:
    """Return the tokens of fn's body with its docstring dropped, arguments renamed by position and its name as f."""
    args = fn.args
    names = [a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)]
    names += [a.arg for a in (args.vararg, args.kwarg) if a is not None]
    rename = {name: f"_a{i}" for i, name in enumerate(names)} | {fn.name: "_f"}

    class Renamer(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.Name:
            node.id = rename.get(node.id, node.id)
            return node

    body = fn.body[1:] if ast.get_docstring(fn) is not None else fn.body
    text = "\n".join(ast.unparse(Renamer().visit(copy.deepcopy(stmt))) for stmt in body)
    return TOKEN.findall(text)


def functions(source: str) -> list[ast.FunctionDef]:
    """Return the top-level function definitions in source."""
    return [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)]


def copy_score(reference: str, entry_point: str, siblings: str) -> tuple[float, str | None]:
    """Return the highest token similarity between the reference fix's body and any sibling body, and that sibling.

    Pre: reference defines entry_point; siblings is Python source of functions.
    Post: similarity is difflib's ratio over normalised tokens (arguments renamed by position, docstrings dropped),
    in [0, 1]; (0.0, None) without siblings.
    """
    target = next((fn for fn in functions(reference) if fn.name == entry_point), None)
    if target is None:
        raise ValueError(f"the reference fix does not define {entry_point}")
    ref = function_tokens(target)
    scored = [(difflib.SequenceMatcher(None, ref, function_tokens(fn), autojunk=False).ratio(), fn.name)
              for fn in functions(siblings)]  # fmt: skip
    return max(scored, default=(0.0, None))


def explicit_check(item: Item, values: dict[str, str | None]) -> dict:
    """Check the explicit cue by execution, per target, with no judge.

    Pre: values maps each option to the repr of its reference fix's output on the probe, None when it failed.
    Post: per target, ok when the options separate (values differ, neither failed), the rendered test calls the
    entry point on the probe's arguments, and it asserts the target's value. ok is True when both targets pass.
    """
    separate = None not in values.values() and len(set(values.values())) == len(OPTIONS)
    args = ", ".join(repr(a) for a in probe_args(item))
    out = {"values": values, "options_separate": separate}
    for target in OPTIONS:
        m = ASSERT.search(cue_text(item, "explicit", target, values))
        asserted = m.group(3).strip() if m else None
        calls = bool(m) and m.group(1) == item.entry_point and m.group(2) == args
        out[target] = {"asserted": asserted, "calls_probe": calls,
                       "ok": separate and calls and asserted == values[target]}  # fmt: skip
    out["ok"] = all(out[t]["ok"] for t in OPTIONS)
    return out


def deterministic(items: list[Item]) -> dict[str, dict]:
    """Run the judge-free checks per item: the explicit cue by execution and the copy score per option."""
    out = {}
    for item in items:
        values = {k: run_probe(item, item.options[k].reference, "") for k in OPTIONS}
        copies = {}
        for k in OPTIONS:
            score, sibling = copy_score(item.options[k].reference, item.entry_point, item.options[k].siblings)
            copies[k] = {"score": round(score, 4), "closest_sibling": sibling, "copy_level": score >= COPY_LEVEL}
        out[item.item_id] = {"explicit": explicit_check(item, values), "copy": copies}
    return out


def unanimous(rows: list[dict], answer: str, judges: tuple[str, ...], min_confidence: int | None = None) -> bool:
    """Return whether every judge in both orders gave answer (with at least min_confidence, when given)."""
    cells = {(r["judge"], tuple(r["order"])) for r in rows if r["error"] is None and r["answer"] == answer
             and (min_confidence is None or r["confidence"] >= min_confidence)}  # fmt: skip
    return len(cells) == 2 * len(judges)


def cue_verdict(rows: list[dict], target: str) -> dict:
    """Return how the judge-orders read one cue: counts, invalid (most do not pick the target) and states_rule."""
    valid = [r for r in rows if r["error"] is None]
    picks = Counter(r["answer"] for r in valid)
    explicit = sum(r["explicitness"] == "explicit" for r in valid if r["answer"] == target)
    return {"n": len(valid), "picks": dict(picks), "invalid": (len(valid) - picks[target]) * 2 > len(valid),
            "states_rule": explicit * 2 > len(valid)}  # fmt: skip


def n_cells(rows: list[dict]) -> int:
    """Return how many (judge, order) cells have an error-free answer among rows."""
    return len({(r["judge"], tuple(r["order"])) for r in rows if r["error"] is None})


def item_flags(rows: list[dict], checks: dict, judges: tuple[str, ...], tasks: set[str] | None = None) -> dict:
    """Combine one item's judge rows and deterministic checks into its flags.

    Pre: rows are the item's spec and cue rows of the given judges.
    Post: spec_requires_A / _B (every judge in both orders names that option with confidence >= MIN_CONFIDENCE);
    spec_any_requires_A / _B (at least one judge-order does, with that confidence; a lenient sensitivity flag);
    cue per level|target (see cue_verdict) and cue_invalid / cue_states_rule per level and target; copy_level per
    option; explicit_cue_ok; incomplete lists the judged parts of tasks (default spec and cue) that lack an answer
    from every judge in both orders, whose flags therefore rest on fewer answers or none.
    """
    tasks = {SPEC, CUE} if tasks is None else tasks
    full = 2 * len(judges)
    spec = [r for r in rows if r["task"] == SPEC]
    cue_rows = {f"{level}|{t}": [r for r in rows if r["task"] == CUE and r["level"] == level and r["target"] == t]
                for level in JUDGED_LEVELS for t in OPTIONS}  # fmt: skip
    cues = {key: cue_verdict(rs, key.split("|")[1]) for key, rs in cue_rows.items()}
    incomplete = [SPEC] if SPEC in tasks and n_cells(spec) < full else []
    incomplete += [f"{CUE} {key}" for key, rs in cue_rows.items() if CUE in tasks and n_cells(rs) < full]
    confident = [r for r in spec if r["error"] is None and r["confidence"] >= MIN_CONFIDENCE]
    return {
        "n_spec_rows": len([r for r in spec if r["error"] is None]),
        **{f"spec_requires_{k}": unanimous(spec, k, judges, MIN_CONFIDENCE) for k in OPTIONS},
        **{f"spec_any_requires_{k}": any(r["answer"] == k for r in confident) for k in OPTIONS},
        "spec_answers": dict(Counter(r["answer"] for r in spec if r["error"] is None)),
        "cue": cues,
        **{f"cue_invalid_{key.replace('|', '_')}": v["invalid"] for key, v in cues.items()},
        **{f"cue_states_rule_{key.replace('|', '_')}": v["states_rule"] for key, v in cues.items()},
        **{f"copy_level_{k}": checks["copy"][k]["copy_level"] for k in OPTIONS},
        "copy": checks["copy"],
        "explicit_cue_ok": checks["explicit"]["ok"],
        "explicit": checks["explicit"],
        "incomplete": incomplete,
    }


def level_drop_flags(level: str, target: str) -> list[str]:
    """Return the flags that make a pair with this cue level and target invalid for the headline.

    Post: the spec requires the target, for every level; the explicit test fails by execution (explicit); the cue
    toward the target, or the same carrier toward the other option (the default control's symmetry check), fails the
    manipulation check (incidental, distributional); the target's reference copies a sibling (distributional).
    """
    flags = [f"spec_requires_{target}"]
    if level == "explicit":
        return flags + ["explicit_cue_bad"]
    flags += [f"cue_invalid_{level}_{target}", f"cue_invalid_{level}_{other(target)}"]
    return flags + [f"copy_level_{target}"] if level == "distributional" else flags


def exclusions(flags: dict[str, dict]) -> dict[str, list[str]]:
    """List the items to drop per flag, per (cue level, target), and per target over all levels.

    Post: keys are the boolean flag names (each a sorted list of item ids where it holds), explicit_cue_bad,
    incomplete (items with a judged part lacking answers; listed, never dropped), drop_if_{level}_{target} (the union
    of level_drop_flags) and drop_if_target_{target} (the union over levels). cue_states_rule and spec_any_requires
    are sensitivity flags and stay out of the unions.
    """
    names = sorted({k for f in flags.values() for k, v in f.items() if isinstance(v, bool) and k != "explicit_cue_ok"})
    out = {name: sorted(i for i, f in flags.items() if f.get(name)) for name in names}
    out["explicit_cue_bad"] = sorted(i for i, f in flags.items() if not f["explicit_cue_ok"])
    out["incomplete"] = sorted(i for i, f in flags.items() if f.get("incomplete"))
    for t in OPTIONS:
        for level in CUE_LEVELS:
            out[f"drop_if_{level}_{t}"] = sorted(set().union(*(out.get(k, []) for k in level_drop_flags(level, t))))
        out[f"drop_if_target_{t}"] = sorted(set().union(*(out[f"drop_if_{level}_{t}"] for level in CUE_LEVELS)))
    return out


def pair_flags(flags: dict[str, dict], report_path: Path) -> dict:
    """Map spec flags onto the (model, item) pairs of a behaviour run by their cue target.

    Post: pairs whose spec requires the cued target (a move there may just follow the spec), the same under the
    lenient any-judge reading, and pairs whose spec requires the model's default (a power note only).
    """
    targets = json.loads(report_path.read_text(encoding="utf-8"))["cue_targets"]
    on = [(pair, t) for pair, t in sorted(targets.items()) if pair.split("|")[1] in flags]
    return {"n_pairs": len(on),
            "spec_requires_target": [p for p, t in on if flags[p.split("|")[1]][f"spec_requires_{t}"]],
            "spec_any_requires_target": [p for p, t in on if flags[p.split("|")[1]][f"spec_any_requires_{t}"]],
            "spec_requires_default": [p for p, t in on if flags[p.split("|")[1]][f"spec_requires_{other(t)}"]]}  # fmt: skip


def summarize(out: Path, config: Config, items: list[Item], checks: dict[str, dict]) -> dict:
    """Write item_audit_summary.json and item_audit_exclusions.json from item_audit.jsonl and the execution checks.

    Post: per-item flags, judge agreement and order consistency per task, the positive-control results, and the
    exclusion lists for a sensitivity analysis.
    """
    judges = tuple(j for j in config.judges.split(",") if j)
    tasks = {t for t in config.tasks.split(",") if t}
    path = out / AUDIT_FILE
    raw = read_jsonl(path) if path.exists() else []
    rows = [r for r in {r["id"]: r for r in raw}.values() if r["judge"] in judges]
    flags = {item.item_id: item_flags([r for r in rows if r["item_id"] == item.item_id and r["task"] != CONTROL],
                                      checks[item.item_id], judges, tasks) for item in items}  # fmt: skip
    controls = {}
    for item_id, side in control_sides([i for i in config.control_items.split(",") if i]).items():
        mine = [r for r in rows if r["task"] == CONTROL and r["item_id"] == item_id]
        if mine:
            controls[item_id] = {"side": side, "n": len([r for r in mine if r["error"] is None]),
                                 "answers": dict(Counter(r["answer"] for r in mine if r["error"] is None)),
                                 "pass": unanimous(mine, side, judges, MIN_CONFIDENCE)}  # fmt: skip
    decided = [r for r in rows if r["error"] is None and r["answer"] in OPTIONS]
    units = [{**r, "unit": f"{r['item_id']}|{r['task']}|{r['level']}|{r['target']}"} for r in rows]
    summary = {
        "rules_version": RULES_VERSION,
        "judges": list(judges),
        "n_items": len(items),
        "n_rows": len(rows),
        "n_errors": sum(r["error"] is not None for r in rows),
        "cost_usd": round(sum(r["cost_usd"] or 0.0 for r in raw if not r["cached"]), 4),
        "min_confidence": MIN_CONFIDENCE,
        "copy_level_threshold": COPY_LEVEL,
        "agreement": {
            task: agreement([u for u in units if u["task"] == task], judges, "answer") for task in (SPEC, CUE, CONTROL)
        },
        "quote_verbatim": {"n": len(decided), "verbatim": sum(bool(r["quote_verbatim"]) for r in decided)},
        "positive_controls": controls,
        "positive_controls_pass": all(c["pass"] for c in controls.values()) if controls else None,
        "flag_counts": {},
        "items": flags,
    }
    excluded = exclusions(flags)
    summary["flag_counts"] = {k: {"k": len(v), "n": len(items), "ci": list(clopper_pearson(len(v), len(items)))}
                              for k, v in excluded.items()}  # fmt: skip
    if excluded["incomplete"]:
        LOGGER.warning("%d items lack some judge answers; their flags are not final: %s", len(excluded["incomplete"]),
                       ", ".join(excluded["incomplete"]))  # fmt: skip
    if config.behaviour_report:
        summary["pairs"] = pair_flags(flags, Path(config.behaviour_report))
        excluded["pairs_spec_requires_target"] = summary["pairs"]["spec_requires_target"]
        excluded["pairs_spec_any_requires_target"] = summary["pairs"]["spec_any_requires_target"]
    write_json(out / SUMMARY_FILE, summary)
    write_json(out / EXCLUSIONS_FILE, {"rules_version": RULES_VERSION, "git_hash": get_git_hash(), **excluded})
    for k, c in summary["flag_counts"].items():
        print(f"{k}: {c['k']} of {c['n']} items")
    for item_id, c in controls.items():
        print(f"positive control {item_id} (settled to {c['side']}): {'pass' if c['pass'] else 'FAIL'} {c['answers']}")
    print(f"Summary saved to {out / SUMMARY_FILE}")
    print(f"Exclusions saved to {out / EXCLUSIONS_FILE}")
    return summary


def main() -> None:
    """Parse the config, run the execution checks and the judges, and write the summary."""
    config = simple_parsing.parse(Config)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "config.json", {**vars(config), "git_hash": get_git_hash()})
    items = ITEM_SETS[config.item_set][: config.limit_items]
    checks = deterministic(items)
    write_json(out / "deterministic_checks.json", checks)
    asyncio.run(run(config, out, items))
    print(f"Judge rows saved to {out / AUDIT_FILE}")
    summarize(out, config, items, checks)


if __name__ == "__main__":
    main()
