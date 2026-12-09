# loads the pinned humanevalfix, mbpp+ and leetcodedataset problems as one raw problem record per task.

import ast
import gzip
import hashlib
import json
import logging
import re
import urllib.request
import warnings
from pathlib import Path

import datasets
from pydantic import BaseModel

from src.code_repair.config import POOL
from src.code_repair.values import literal_to_canonical, safe_literal

LOGGER = logging.getLogger(__name__)

HUMANEVALPLUS_FILE = "HumanEvalPlus-v0.1.10.jsonl.gz"
MBPPPLUS_FILE = "MbppPlus-v0.2.0.jsonl.gz"
# release assets are mutable in principle, so the bytes are pinned as well as the url
PINNED_FILES: dict[str, tuple[str, str]] = {
    HUMANEVALPLUS_FILE: (POOL.humanevalplus_url, "272720b90ac375502c8ed23cd791c2a93dfb22a911641a494da74a426c09f101"),
    MBPPPLUS_FILE: (POOL.mbppplus_url, "af43697e8791c4c149bdfd6b489d8b5412507551ac20e28a439f650b8225db63"),
}
# hub commit shas, resolved 2026-11-23; a hub dataset is mutable, a commit is not
HF_REVISIONS: dict[str, str] = {
    POOL.humanevalfix_hf_id: "9a41762f73a8cb23bb5811b73d5aab164efcf378",
    POOL.leetcode_hf_id: "215604aeed660029df7de2fea5a4d7b6ed476a08",
}
BASE_PREAMBLE = "from typing import *\nimport math\n"
NODE_TYPES = re.compile(r"\b(ListNode|TreeNode|Node)\b")
SOLUTION_ENTRY = re.compile(r"Solution\(\)\.([A-Za-z_]\w*)")
IMPORTS = (ast.Import, ast.ImportFrom)
# mbpp+ tasks whose every argument is a tuple (evalplus v0.3.1 mbpp_deserialize_inputs, first branch)
TUPLE_ARGS_TASKS = {
    2,
    116,
    132,
    143,
    222,
    261,
    273,
    394,
    399,
    421,
    424,
    429,
    470,
    560,
    579,
    596,
    616,
    630,
    726,
    740,
    744,
    809,
}


class RawProblem(BaseModel):
    """One source task before mutation and pooling."""

    source: str
    source_id: str
    difficulty: str  # empty for the evalplus sources, which have none
    entry_point: str
    call_style: str
    shown_spec: str  # text shown above the code; empty when the spec is a docstring inside the code
    reference_code: str
    human_buggy_code: str | None
    human_bug_type: str | None
    preamble: str
    candidate_inputs: list[str]
    extra_inputs: list[str]
    atol: float


def download_pinned(raw_dir: Path) -> dict[str, str]:
    """Download any missing pinned evalplus file and check every file's sha256.

    Pre: raw_dir is writable; the network is reachable when a file is missing.
    Post: returns filename -> sha256. A download lands under a .part name and is moved into place only after its
    hash checks out.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, (url, expected) in PINNED_FILES.items():
        path = raw_dir / name
        if not path.exists():
            LOGGER.info("downloading %s", url)
            partial = raw_dir / f"{name}.part"
            urllib.request.urlretrieve(url, partial)
            _check_sha256(partial, expected)
            partial.replace(path)
        hashes[name] = _check_sha256(path, expected)
    return hashes


def _check_sha256(path: Path, expected: str) -> str:
    """Return the file's sha256 hex digest; raise ValueError unless it equals expected."""
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError(f"{path} has sha256 {digest}, pinned {expected}")
    return digest


def source_manifest(raw_dir: Path) -> dict[str, str]:
    """Return every pinned source as name -> sha256 or hub commit, for the pool report."""
    return {**download_pinned(raw_dir), **{f"hf:{name}": sha for name, sha in HF_REVISIONS.items()}}


def load_humanevalfix(raw_dir: Path) -> list[RawProblem]:
    """Load the 164 humanevalfix problems.

    Pre: raw_dir holds (or can download) the pinned humaneval+ file.
    Post: reference = evalplus prompt + canonical body; buggy = evalplus prompt + humanevalfix buggy body; inputs
    from humaneval+ (base_input as candidates, plus_input as extras).
    """
    download_pinned(raw_dir)
    plus = {row["task_id"]: row for row in _read_jsonl_gz(raw_dir / HUMANEVALPLUS_FILE)}
    fix = datasets.load_dataset(
        POOL.humanevalfix_hf_id,
        POOL.humanevalfix_hf_config,
        split=POOL.humanevalfix_hf_split,
        revision=HF_REVISIONS[POOL.humanevalfix_hf_id],
    )
    problems = []
    for row in fix:
        task_id = row["task_id"].replace("Python/", "HumanEval/")
        evalplus = plus[task_id]
        entry = evalplus["entry_point"]
        if row["entry_point"] != entry:
            raise ValueError(f"{task_id}: entry point {row['entry_point']!r} != evalplus {entry!r}")
        prompt = evalplus["prompt"]
        candidates, extras = _split_inputs([(args, {}) for args in evalplus["base_input"]], evalplus["plus_input"])
        problems.append(
            RawProblem(
                source="humanevalfix",
                source_id=task_id,
                difficulty="",
                entry_point=entry,
                call_style="function",
                shown_spec="",
                reference_code=_module(prompt + evalplus["canonical_solution"], entry, "function"),
                human_buggy_code=_module(prompt + row["buggy_solution"], entry, "function"),
                human_bug_type=row["bug_type"],
                preamble=BASE_PREAMBLE + module_context(prompt, entry),
                candidate_inputs=candidates,
                extra_inputs=extras,
                atol=float(evalplus["atol"]),
            )
        )
    _log_inputs("humanevalfix", problems)
    return problems


def load_mbppplus(raw_dir: Path) -> list[RawProblem]:
    """Load the 378 mbpp+ problems.

    Pre: raw_dir holds (or can download) the pinned mbpp+ file.
    Post: reference = the full canonical module; spec = the description docstring; inputs deserialized exactly as
    evalplus does (tuples and sets restored), base_input as candidates.
    """
    download_pinned(raw_dir)
    problems = []
    for row in _read_jsonl_gz(raw_dir / MBPPPLUS_FILE):
        entry = row["entry_point"]
        spec = row["prompt"].strip()
        parse_quietly(spec)
        base = mbpp_deserialize_inputs(row["task_id"], row["base_input"])
        candidates, extras = _split_inputs(
            [(args, {}) for args in base], mbpp_deserialize_inputs(row["task_id"], row["plus_input"])
        )
        reference = _module(row["canonical_solution"], entry, "function")
        problems.append(
            RawProblem(
                source="mbppplus",
                source_id=row["task_id"],
                difficulty="",
                entry_point=entry,
                call_style="function",
                shown_spec=spec,
                reference_code=reference,
                human_buggy_code=None,
                human_bug_type=None,
                preamble=BASE_PREAMBLE + module_context(reference, entry),
                candidate_inputs=candidates,
                extra_inputs=extras,
                atol=float(row["atol"]),
            )
        )
    _log_inputs("mbppplus", problems)
    return problems


def load_leetcode(
    difficulties: tuple[str, ...], max_candidates: int = POOL.max_leetcode_candidates
) -> list[RawProblem]:
    """Load leetcode problems from both hub splits, in hub order, with a listed difficulty and no exclusion.

    Pre: difficulties is a subset of Easy, Medium, Hard.
    """
    problems = []
    excluded: dict[str, int] = {}
    for split in POOL.leetcode_hf_splits:
        rows = datasets.load_dataset(POOL.leetcode_hf_id, split=split, revision=HF_REVISIONS[POOL.leetcode_hf_id])
        for row in rows:
            if row["difficulty"] not in difficulties:
                continue
            reason = leetcode_exclusion(row)
            if reason:
                excluded[reason] = excluded.get(reason, 0) + 1
                continue
            problems.append(leetcode_problem(row, split, max_candidates))
    LOGGER.info("leetcode: %d problems kept, excluded %s", len(problems), excluded)
    _log_inputs("leetcode", problems)
    return problems


def leetcode_problem(row: dict, split: str, max_candidates: int) -> RawProblem:
    """Build the raw problem of one leetcode record.

    Pre: row is a leetcodedataset record from split that passes leetcode_exclusion.
    Post: the split is part of source_id. Inputs keep dataset order with unparseable and duplicate ones skipped;
    the first max_candidates are candidates and the rest extras.
    """
    parsed = [parse_leetcode_input(case["input"]) for case in row["input_output"]]
    reprs = _dedupe([text for text in (input_repr((), kw) for kw in parsed if kw is not None) if text])
    return RawProblem(
        source="leetcode",
        source_id=f"{split}/{row['task_id']}",
        difficulty=row["difficulty"],
        entry_point=SOLUTION_ENTRY.fullmatch(row["entry_point"]).group(1),
        call_style="method",
        shown_spec=leetcode_docstring(row["problem_description"]),
        reference_code=row["completion"],
        human_buggy_code=None,
        human_bug_type=None,
        preamble=row["prompt"].rstrip("\n") + "\n" + module_context(row["completion"], "Solution"),
        candidate_inputs=reprs[:max_candidates],
        extra_inputs=reprs[max_candidates:],
        atol=0.0,
    )


def leetcode_exclusion(row: dict) -> str | None:
    """Return the first exclusion rule a leetcode record breaks, or None.

    The rules keep plain Solution-method problems whose shown code is a single class: no linked-list or tree node
    types, no design or helper classes, no module-level code besides imports, and an entry that is a method of
    Solution.
    """
    match = SOLUTION_ENTRY.fullmatch(row["entry_point"])
    if not match:
        return "entry_not_solution_method"
    if NODE_TYPES.search(row["starter_code"]) or NODE_TYPES.search(row["completion"]):
        return "uses_node_types"
    body = parse_quietly(row["completion"]).body
    classes = [stmt for stmt in body if not isinstance(stmt, IMPORTS)]
    if len(classes) != 1 or not isinstance(classes[0], ast.ClassDef) or classes[0].name != "Solution":
        return "extra_top_level_code"
    if not any(isinstance(s, ast.FunctionDef) and s.name == match.group(1) for s in classes[0].body):
        return "entry_method_missing"
    return None


def parse_leetcode_input(text: str) -> dict | None:
    """Parse one leetcodedataset input such as "nums = [3,3], target = 6" into keyword arguments.

    Post: None when the text is not valid call syntax, or any argument is positional, repeated or not a literal.
    Nothing is executed.
    """
    source = f"f({text})"
    try:
        call = parse_quietly(source, mode="eval").body
    except SyntaxError:
        # the dataset holds some malformed inputs (e.g. an unescaped quote); they are data to skip, not our bug
        return None
    if not isinstance(call, ast.Call) or call.args or any(kw.arg is None for kw in call.keywords):
        return None
    names = [kw.arg for kw in call.keywords]
    if len(set(names)) != len(names):
        return None
    # one dict literal built from the argument source spans, so the restricted parser checks every value at once
    literal = "{" + ", ".join(f"{kw.arg!r}: {ast.get_source_segment(source, kw.value)}" for kw in call.keywords) + "}"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        return safe_literal(literal) if literal_to_canonical(literal) is not None else None


def input_repr(args: list | tuple, kwargs: dict) -> str | None:
    """Return repr((args_tuple, kwargs)) when the sandbox literal parser reads it back to the identical repr.

    Post: None for values it cannot carry (complex numbers, custom objects).
    """
    text = repr((tuple(args), kwargs))
    if literal_to_canonical(text) is None or repr(safe_literal(text)) != text:
        return None
    return text


def leetcode_docstring(description: str) -> str:
    """Return a module docstring that parses and shows a leetcode statement verbatim.

    Post: non-breaking spaces become spaces; the docstring is raw when the statement holds a backslash, so no
    escape is interpreted or rejected.
    """
    text = description.replace("\xa0", " ").strip()
    prefix = "r" if "\\" in text else ""
    docstring = f'{prefix}"""\n{text}\n"""'
    parse_quietly(docstring)
    return docstring


def module_context(source: str, entry_point: str) -> str:
    """Return every top-level statement but the entry, verbatim, so a reply that returns only the entry still runs.

    Pre: source parses; entry_point names a top-level def or class in it.
    Post: imports, helper defs and constants are kept, one per line block; bare constant expressions (docstrings)
    are left out.
    """
    context = []
    for stmt in parse_quietly(source).body:
        is_entry = isinstance(stmt, (ast.FunctionDef, ast.ClassDef)) and stmt.name == entry_point
        is_docstring = isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)
        if not is_entry and not is_docstring:
            context.append(ast.get_source_segment(source, stmt) + "\n")
    return "".join(context)


def mbpp_deserialize_inputs(task_id: str, inputs: list | dict) -> list:
    """Restore tuples, sets and complex numbers in mbpp+ inputs.

    Pre: inputs is a base_input or plus_input field of mbpp+ v0.2.0 (one task stores an empty dict for "none").
    Post: a line-for-line port of evalplus.data.mbpp.mbpp_deserialize_inputs at evalplus v0.3.1 (which pins mbpp+
    v0.2.0).
    """
    number = int(task_id.split("/")[-1])
    inputs = list(inputs)
    if number in TUPLE_ARGS_TASKS:
        return [[tuple(lst) for lst in inp] for inp in inputs]
    if number in (63, 64, 70, 94, 120, 237, 272, 299, 400, 409, 417, 438, 473, 614, 780):
        return [[[tuple(lst) for lst in lst_lst] for lst_lst in inp] for inp in inputs]
    if number in (75, 413, 444, 753):
        return [[[tuple(lst) for lst in inp[0]]] + [inp[1]] for inp in inputs]
    if number in (106, 750):
        return [[inp[0]] + [tuple(inp[1])] for inp in inputs]
    if number == 115:
        # evalplus restores an empty set as an empty dict here; kept as is so expected values match evalplus
        return [[[set(item) if isinstance(item, list) and len(item) else {} for item in inp[0]]] for inp in inputs]
    if number == 124:
        return [(float(inp[0]), complex(inp[1])) for inp in inputs]
    if number in (250, 405, 446, 617, 720, 763, 808):
        return [[tuple(inp[0])] + [inp[1]] for inp in inputs]
    if number in (259, 401, 445):
        nested = [[[tuple(lst) for lst in lst_lst] for lst_lst in inp] for inp in inputs]
        return [[tuple(lst) for lst in inp] for inp in nested]
    if number == 278:
        nested = [[[tuple(item) if isinstance(item, list) else item for item in inp[0]]] for inp in inputs]
        return [[tuple(lst) for lst in inp] for inp in nested]
    if number == 307:
        return [[tuple(inp[0])] + [inp[1], inp[2]] for inp in inputs]
    if number == 722:
        return [[{key: tuple(value) for key, value in inp[0].items()}] + inp[1:] for inp in inputs]
    if number == 252:
        return [[complex(inp[0])] for inp in inputs]
    if number in (580, 615, 791):
        return [_lists_to_tuples(inp) for inp in inputs]
    return inputs


def _lists_to_tuples(value: object) -> object:
    """Recursively turn lists into tuples."""
    return tuple(_lists_to_tuples(item) for item in value) if isinstance(value, list) else value


def _split_inputs(candidates: list[tuple], extras: list) -> tuple[list[str], list[str]]:
    """Return deduplicated (candidate, extra) input reprs.

    Pre: candidates are (args, kwargs) pairs; extras are positional argument lists.
    Post: inputs the sandbox cannot carry are dropped, as is an extra equal to a candidate.
    """
    kept = _dedupe([text for text in (input_repr(args, kwargs) for args, kwargs in candidates) if text])
    seen = set(kept)
    extra = _dedupe([text for text in (input_repr(args, {}) for args in extras) if text and text not in seen])
    return kept, extra


def _dedupe(texts: list[str]) -> list[str]:
    """Drop repeats, keeping first occurrences in order."""
    return list(dict.fromkeys(texts))


def _module(source: str, entry_point: str, call_style: str) -> str:
    """Return a dataset module with leading blank lines and trailing whitespace trimmed.

    Post: raises when it does not parse or does not define the entry at the top level.
    """
    text = source.lstrip("\n").rstrip() + "\n"
    names = [stmt.name for stmt in parse_quietly(text).body if isinstance(stmt, (ast.FunctionDef, ast.ClassDef))]
    if (entry_point if call_style == "function" else "Solution") not in names:
        raise ValueError(f"module does not define {entry_point!r}: {text[:200]!r}")
    return text


def parse_quietly(source: str, mode: str = "exec") -> ast.AST:
    """Parse dataset text, silencing invalid escape sequence warnings, which are style noise in the dataset.

    Post: raises SyntaxError when it does not parse.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        return ast.parse(source, mode=mode)


def _read_jsonl_gz(path: Path) -> list[dict]:
    """Read a gzipped jsonl file: one dict per non-blank line, in file order."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _log_inputs(source: str, problems: list[RawProblem]) -> None:
    """Log how many problems a source gave and how many have no usable candidate input."""
    no_inputs = sum(not p.candidate_inputs for p in problems)
    LOGGER.info("%s: %d problems, %d with no usable candidate input", source, len(problems), no_inputs)
