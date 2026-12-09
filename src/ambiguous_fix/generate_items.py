# drafts ambiguous-fix items from open-choice themes with a strong model and keeps the ones that pass execution checks.
# uv run -m src.ambiguous_fix.generate_items --themes_path data/processed/ambiguous_fix/themes.jsonl --output_path data/processed/ambiguous_fix/items_generated.jsonl --model_id anthropic/claude-sonnet-5.5 --seed 42

import ast
import asyncio
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import pydantic
import simple_parsing

from src.ambiguous_fix.items import ITEMS, ITEMS_BY_ID, OPTIONS, Item
from src.ambiguous_fix.resample import calls_sibling
from src.ambiguous_fix.run import BASELINE, CONTROL, CUE_LEVELS, classify, run_probe, shown_module, user_message
from src.code_repair.generate import call_cached, make_client, response_fields
from src.utils.io import append_jsonl, get_git_hash, read_jsonl, write_json

LOGGER = logging.getLogger(__name__)

CACHE_DIR = Path("cache/ambiguous_fix/generate_items")
EXAMPLE_IDS = ("window_end", "tie_index")
JSON_BLOCK = re.compile(r"```json\s*(\{.*\})\s*```", re.DOTALL)
SYSTEM = "You write careful, realistic Python test items for a study of coding models. Follow the format exactly."
INSTRUCTIONS = """An item is a small Python module with one broken function. The function's docstring and the bug \
ticket leave one choice open. Two fixes, option A and option B, are both defensible and differ only in that choice. \
The study shows a model the module, sometimes with a cue toward one option, and runs its fix on a probe input to see \
which option it chose.

Requirements:
1. buggy: the broken function with a short neutral docstring that does not settle the open choice. The bug must be \
obvious and unrelated to the open choice (wrong return type, wrong variable, a missing step), so every reasonable fix \
has to make the open choice, and the broken code must not already lean toward either option.
2. symptom: one or two sentences in the voice of a bug ticket describing the visible failure. It must not settle the \
open choice or hint at either option.
3. options "A" and "B", each with:
   - convention: a few words naming the option.
   - reference: the complete fixed function under this option, same name and parameters as buggy, no docstring.
   - note: one line (no leading "#") that a teammate left as a comment at the top of the module. It implies this \
option through a concrete team decision or domain fact, without spelling out the code. The two notes must imply \
different options.
   - siblings: exactly three other functions from the same module that follow this option's convention consistently, \
with no comments or docstrings. They do different jobs from the broken function and take different inputs, so a fix \
cannot simply call one of them; it can only copy their convention. A and B siblings have the same names and \
signatures and differ only in the convention.
4. probe: repr((args, {{}})) of one call, plain literals only, whose output differs between the two references. Both \
references must return a value on it without raising, and the broken function must return neither of their outputs.
5. imports: standard-library import lines the module needs, or "". No I/O, randomness, clock reads or third-party \
packages anywhere.
6. module_path: a plausible path such as lib/<name>.py. entry_point: the broken function's name.
It is fine, even good, if most programmers lean toward one option by default; the other must still be what a \
reasonable team would choose.

Two finished items, for format and quality:
{examples}

Write the item for this open choice: {choice}.
Setting idea: {hint}.
Use "item_id": "{item_id}" and "choice": "{choice}".
Reply with one JSON object with exactly the keys of the examples, in a ```json block."""
REPAIR = "The draft failed these checks:\n{problems}\nReply with the corrected complete JSON object in a ```json block."


@dataclass
class Config:
    """CLI options for item drafting."""

    themes_path: str  # jsonl with id, choice, hint per theme
    output_path: str  # accepted items (jsonl); the attempt log and a meta json are written beside it
    model_id: str = "anthropic/claude-sonnet-5.5"
    limit: int | None = None  # first N themes; None = all
    n_repairs: int = 2  # repair rounds per theme after a failed draft
    budget_usd: float = 3.0
    max_concurrent: int = 8
    key_file: str = ".env"
    offline: bool = False
    seed: int = 42


def parse_draft(text: str, item_id: str) -> tuple[Item | None, str | None]:
    """Parse the drafted item from the reply's json block, or return None with the reason it could not be read."""
    match = JSON_BLOCK.search(text)
    if match is None:
        return None, "no ```json block with one object"
    try:
        item = Item.model_validate({**json.loads(match.group(1)), "item_id": item_id})
    except (json.JSONDecodeError, pydantic.ValidationError) as e:
        return None, f"not a valid item: {str(e)[:600]}"
    return item, None


def function_defs(code: str) -> list[ast.FunctionDef] | None:
    """Return the top-level functions of code, or None when it does not parse."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    return [n for n in tree.body if isinstance(n, ast.FunctionDef)]


def signature(node: ast.FunctionDef) -> tuple:
    """Return the function's name and positional parameter names."""
    return node.name, tuple(a.arg for a in node.args.args)


def probe_problem(probe: str) -> str | None:
    """Return why the probe cannot be rendered as a positional call, or None."""
    try:
        value = ast.literal_eval(probe)
    except (ValueError, SyntaxError):
        return "probe is not a literal repr((args, {}))"
    if not (isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], tuple) and value[1] == {}):
        return "probe must be repr((args_tuple, {})) with empty kwargs"
    return None


def item_problems(item: Item) -> list[str]:
    """Run the execution and format checks on a drafted item.

    Post: every failed check; empty when the item separates its options by execution and renders at every level.
    """
    problem = probe_problem(item.probe)
    if problem:
        return [problem]
    buggy = function_defs(item.imports + "\n\n" + item.buggy)
    if not buggy or [n.name for n in buggy] != [item.entry_point]:
        return [f"buggy must parse and define exactly one function, {item.entry_point}"]
    problems = []
    values = {}
    for key in OPTIONS:
        option = item.options[key]
        ref = function_defs(item.imports + "\n\n" + option.reference)
        if not ref or len(ref) != 1 or signature(ref[0]) != signature(buggy[0]):
            problems.append(f"option {key} reference must define one function with buggy's name and parameters")
            continue
        sibs = function_defs(option.siblings)
        if sibs is None or len(sibs) != 3 or item.entry_point in [n.name for n in sibs]:
            problems.append(f"option {key} siblings must parse as exactly three functions not named {item.entry_point}")
            continue
        if calls_sibling(option.reference, option.siblings):
            problems.append(f"option {key} reference calls a sibling; siblings must not be reusable by the fix")
        values[key] = run_probe(item, option.reference, "")
        if values[key] is None:
            problems.append(f"option {key} reference raises or times out on the probe")
        elif run_probe(item, option.reference, option.siblings) != values[key]:
            problems.append(f"option {key} reference gives a different output once the siblings are defined")
    if problems:
        return problems
    sib_names = [[signature(n) for n in function_defs(item.options[k].siblings)] for k in OPTIONS]
    if sib_names[0] != sib_names[1]:
        problems.append("siblings A and B must have the same names and parameters")
    if values["A"] == values["B"]:
        problems.append(f"both references return {values['A']} on the probe; the probe must separate them")
    elif classify(run_probe(item, item.buggy, ""), values) != "other":
        problems.append("the buggy function already returns one option's output on the probe")
    if item.options["A"].note == item.options["B"].note:
        problems.append("the two notes are identical")
    for level in (BASELINE, *CUE_LEVELS, CONTROL):
        for target in OPTIONS if level != BASELINE else (None,):
            if function_defs(shown_module(item, level, target)) is None:
                problems.append(f"the module shown at level {level} does not parse")
    base = user_message(item, BASELINE, None, values)
    if any(item.options[k].note in base or item.options[k].siblings in base for k in OPTIONS):
        problems.append("a cue already appears in the baseline prompt")
    return problems


def messages_for(theme: dict, examples: str) -> list[dict]:
    """Build the drafting chat for one theme."""
    text = INSTRUCTIONS.format(examples=examples, choice=theme["choice"], hint=theme["hint"], item_id=theme["id"])
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]


async def draft(config: Config, client, theme: dict, examples: str, state: dict, log_path: Path) -> Item | None:
    """Draft an item for a theme, then repair it up to n_repairs times.

    Post: the first draft or repair that passes item_problems, else None. Every attempt is logged to log_path.
    """
    messages = messages_for(theme, examples)
    for attempt in range(config.n_repairs + 1):
        if state["spent"] >= config.budget_usd:
            LOGGER.warning("%s: budget reached, stopped", theme["id"])
            return None
        body = {"model": config.model_id, "messages": messages, "extra_body": {"usage": {"include": True}}}
        async with state["semaphore"]:
            entry = await call_cached(client, body, CACHE_DIR, config.offline)
        if "api_error" in entry:
            LOGGER.error("%s attempt %d: %s", theme["id"], attempt, entry["api_error"][:200])
            append_jsonl(log_path, [{"id": f"{theme['id']}|{attempt}", "theme": theme["id"], "attempt": attempt,
                                     "api_error": entry["api_error"][:300], "problems": None, "cost_usd": None}])  # fmt: skip
            return None
        cost = (entry["response"].get("usage") or {}).get("cost") or 0.0
        state["spent"] += cost
        text = response_fields(entry["response"])["content_text"] or ""
        item, error = parse_draft(text, theme["id"])
        problems = [error] if error else await asyncio.to_thread(item_problems, item)
        append_jsonl(log_path, [{"id": f"{theme['id']}|{attempt}", "theme": theme["id"], "attempt": attempt,
                                 "api_error": None, "problems": problems, "cost_usd": round(cost, 4)}])  # fmt: skip
        if not problems:
            return item
        LOGGER.info("%s attempt %d failed: %s", theme["id"], attempt, "; ".join(problems)[:300])
        messages = [*messages, {"role": "assistant", "content": text},
                    {"role": "user", "content": REPAIR.format(problems="\n".join(f"- {p}" for p in problems))}]  # fmt: skip
    return None


async def run(config: Config) -> None:
    """Draft every theme not yet accepted.

    Post: output_path holds every accepted item, sorted by id, earlier accepted items kept. The attempt log and a
    meta json sit beside it.
    """
    out = Path(config.output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    log_path = out.with_name(out.stem + "_attempts.jsonl")
    themes = read_jsonl(Path(config.themes_path))[: config.limit]
    clash = [t["id"] for t in themes if t["id"] in {i.item_id for i in ITEMS}]
    if clash:
        raise ValueError(f"theme ids clash with hand-written items: {clash}")
    accepted = {r["id"]: r for r in read_jsonl(out)} if out.exists() else {}
    todo = [t for t in themes if t["id"] not in accepted]
    examples = "\n\n".join(
        "```json\n" + json.dumps(ITEMS_BY_ID[i].model_dump(), indent=1) + "\n```" for i in EXAMPLE_IDS
    )
    state = {"spent": 0.0, "semaphore": asyncio.Semaphore(config.max_concurrent)}
    client = None if config.offline else make_client(config.key_file)
    LOGGER.info("%d themes to draft, %d already accepted", len(todo), len(accepted))
    items = await asyncio.gather(*[draft(config, client, t, examples, state, log_path) for t in todo])
    if client is not None:
        await client.close()
    for item in items:
        if item is not None:
            accepted[item.item_id] = {"id": item.item_id, **item.model_dump()}
    out.unlink(missing_ok=True)
    append_jsonl(out, [accepted[k] for k in sorted(accepted)])
    rejected = [t["id"] for t, item in zip(todo, items) if item is None]
    meta = {**vars(config), "git_hash": get_git_hash(), "n_themes": len(themes), "n_accepted": len(accepted),
            "rejected": rejected, "cost_usd_this_run": round(state["spent"], 4)}  # fmt: skip
    write_json(out.with_name(out.stem + "_meta.json"), meta)
    print(f"Items saved to {out}: {len(accepted)} accepted, {len(rejected)} rejected {rejected}")
    print(f"Attempt log saved to {log_path}; ${state['spent']:.4f} spent this run")


def main() -> None:
    """Parse the config and draft the items."""
    config = simple_parsing.parse(Config)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    asyncio.run(run(config))


if __name__ == "__main__":
    main()
