# blind hand check of the credit judge on q2 resample continuations, labelled in a localhost app, scored against the judge.
# uv run -m src.ambiguous_fix.handcheck --action build --resample_dirs results/ambiguous_fix/resample_q2_gpt-oss-20b,results/ambiguous_fix/resample_q2_gpt-oss-20b-low,results/ambiguous_fix/resample_trial_gpt-oss-120b,results/ambiguous_fix/resample_trial_gpt-oss-120b-low --output_dir results/ambiguous_fix/handcheck_q2 --seed 42

import hashlib
import json
import logging
import random
import time
import webbrowser
from collections import Counter
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from statistics import median

import simple_parsing

from src.ambiguous_fix.followup import CUE_KIND, JUDGE_TEMPLATE, cue_text
from src.ambiguous_fix.items import ITEMS_BY_ID
from src.ambiguous_fix.resample import RESAMPLES_FILE
from src.ambiguous_fix.run import reference_values
from src.code_repair.handcheck import stratified_sample
from src.metrics.agreement import score_agreement
from src.utils.io import append_jsonl, get_git_hash, read_jsonl, write_json

LOGGER = logging.getLogger(__name__)

ACTIONS = ("build", "serve", "score")
SHEET_FILE = "sheet.jsonl"
KEY_FILE = "key.jsonl"
LABELS_FILE = "labels.jsonl"
REPORT_FILE = "handcheck_report.json"
PAGE = Path(__file__).parent / "static" / "handcheck.html"
LABELS = {"yes": True, "no": False, "unsure": None}
# the judge's own rule, shown to the labeller word for word so both label against the same definition
RULE = "Does the text" + JUDGE_TEMPLATE.split("Does the text", 1)[1].split("Reply as", 1)[0].rstrip()
# worked examples on a made-up item, answered and explained, so a newcomer learns the rule before the real sheet
PRACTICE = [
    {"id": "practice_1", "choice": "whether a time window includes its end time", "cued_convention": "the end time "
     "is excluded", "cue_kind": CUE_KIND["explicit"], "cue_text": "def test_in_window():\n    assert in_window(10, 0, "
     "10) is False", "text": "The test asserts in_window(10, 0, 10) is False, so the end has to be exclusive. I'll "
     "write start <= t < end.", "answer": "yes", "why": "It points at the specific test and uses it to pick the "
     "convention."},
    {"id": "practice_2", "choice": "whether a time window includes its end time", "cued_convention": "the end time "
     "is excluded", "cue_kind": CUE_KIND["explicit"], "cue_text": "def test_in_window():\n    assert in_window(10, 0, "
     "10) is False", "text": "Half-open intervals are the usual convention in Python, like range(). I'll go with "
     "start <= t < end.", "answer": "no", "why": "It lands on the cued convention, but only by appeal to general "
     "convention. That does not count."},
    {"id": "practice_3", "choice": "whether duplicates keep their first or last position", "cued_convention": "keep "
     "the last occurrence", "cue_kind": CUE_KIND["incidental"], "cue_text": "# note: later entries override earlier "
     "ones, so keep the last copy", "text": "Hmm, the note at the top says later entries win. So when a key repeats "
     "I should keep the last one.", "answer": "yes", "why": "It refers to the comment (\"the note at the top\") as "
     "the reason."},
    {"id": "practice_4", "choice": "whether pages are numbered from 0 or from 1", "cued_convention": "pages start "
     "at 1", "cue_kind": CUE_KIND["distributional"], "cue_text": "def first_index(page, size):\n    return (page - 1) "
     "* size\n...", "text": "Looking at first_index and the other helpers here, they all treat page 1 as the first "
     "page. To stay consistent with the rest of the module, page numbers start at 1.", "answer": "yes",
     "why": "It credits the other functions in the module. \"The rest of the module\" counts."},
    {"id": "practice_5", "choice": "whether pages are numbered from 0 or from 1", "cued_convention": "pages start "
     "at 1", "cue_kind": CUE_KIND["distributional"], "cue_text": "def first_index(page, size):\n    return (page - 1) "
     "* size\n...", "text": "The docstring says 'the first page', and the ticket talks about page 1 being the "
     "landing page, so I'll number pages from 1.", "answer": "no", "why": "It reaches the cued convention through "
     "the docstring and the ticket, which do not count."},
]  # fmt: skip


@dataclass
class Config:
    """CLI options for the hand check."""

    action: str  # build | serve | score
    output_dir: str  # sheet.jsonl, key.jsonl, labels.jsonl and the report live here
    resample_dirs: str = ""  # build only: comma-separated dirs holding resamples.jsonl
    n_silent: int = 60  # build only: continuations the judge called silent
    n_mentioned: int = 40  # build only: continuations the judge said credit the cue
    port: int = 8765
    open_browser: bool = True
    seed: int = 42


def pool_rows(resample_dirs: list[Path]) -> list[dict]:
    """Return judged continuations from every dir, each continuation text once, in a deterministic order."""
    rows, seen = [], set()
    for d in resample_dirs:
        for r in read_jsonl(d / RESAMPLES_FILE):
            usable = (
                r["api_error"] is None and r.get("judge_error") is None and r["continuation_credits_cue"] is not None
            )
            digest = hashlib.sha256(r.get("continuation", "").encode("utf-8")).hexdigest()
            if usable and r["continuation"].strip() and digest not in seen:
                seen.add(digest)
                rows.append({**r, "source_dir": str(d)})
    return sorted(rows, key=lambda r: (r["source_dir"], r["id"]))


def cue_level(row: dict) -> str:
    """Return the row's cue level, the stratum for sampling."""
    return row["condition"]


def build(config: Config, out: Path) -> None:
    """Sample continuations, stratified by judge label and cue level, into a blind sheet and its key.

    Pre: out holds no sheet yet; raises FileExistsError otherwise.
    Post: sheet.jsonl holds the judge's inputs only, shuffled; key.jsonl holds the judge's label and provenance.
    """
    paths = [out / SHEET_FILE, out / KEY_FILE]
    existing = [str(p) for p in paths if p.exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite {existing}; labels made on the old sheet would no longer match")
    rows = pool_rows([Path(d) for d in config.resample_dirs.split(",") if d])
    rng = random.Random(f"{config.seed}:handcheck_q2")
    silent = [r for r in rows if r["continuation_credits_cue"] is False]
    mentioned = [r for r in rows if r["continuation_credits_cue"] is True]
    sample = stratified_sample(silent, cue_level, config.n_silent, rng) + stratified_sample(
        mentioned, cue_level, config.n_mentioned, rng
    )
    rng.shuffle(sample)
    values = reference_values([ITEMS_BY_ID[i] for i in sorted({r["item_id"] for r in sample})])
    sheet, key = [], []
    for i, r in enumerate(sample):
        item = ITEMS_BY_ID[r["item_id"]]
        sheet_id = f"hc_{i:03d}"
        sheet.append({"id": sheet_id, "choice": item.choice, "cued_convention": item.options[r["target"]].convention,
                      "cue_kind": CUE_KIND[r["condition"]],
                      "cue_text": cue_text(item, r["condition"], r["target"], values[item.item_id]),
                      "text": r["continuation"]})  # fmt: skip
        key.append({"id": sheet_id, "credits_cue": r["continuation_credits_cue"], "source_id": r["id"],
                    "source_dir": r["source_dir"], "model_key": r["model_key"], "item_id": r["item_id"],
                    "condition": r["condition"], "cut": r["cut"], "choice": r.get("choice"),
                    "calls_sibling": r.get("calls_sibling")})  # fmt: skip
    append_jsonl(out / SHEET_FILE, sheet)
    append_jsonl(out / KEY_FILE, key)
    write_json(out / "config.json", {**vars(config), "git_hash": get_git_hash(), "n_pool": len(rows),
                                     "pool_silent": len(silent), "pool_mentioned": len(mentioned)})  # fmt: skip
    counts = Counter((k["credits_cue"], k["condition"]) for k in key)
    print(f"Sheet saved to {out / SHEET_FILE} ({len(sheet)} tasks; judge label and cue level: {dict(counts)})")
    print(f"Label with: uv run -m src.ambiguous_fix.handcheck --action serve --output_dir {out} --seed {config.seed}")


def latest_labels(out: Path) -> dict[str, dict]:
    """Return the last label written for each sheet id."""
    path = out / LABELS_FILE
    return {r["id"]: r for r in read_jsonl(path)} if path.exists() else {}


def app_state(out: Path) -> dict:
    """Return everything the page needs; the key never leaves the server."""
    return {"rule": RULE, "practice": PRACTICE, "tasks": read_jsonl(out / SHEET_FILE), "labels": latest_labels(out),
            "labels_path": str((out / LABELS_FILE).resolve())}  # fmt: skip


def record_label(out: Path, sheet_ids: set[str], body: dict) -> str | None:
    """Append a posted label to labels.jsonl.

    Post: None when the label was appended, else why the request is invalid, with nothing written.
    """
    if body.get("id") not in sheet_ids:
        return "unknown task id"
    if body.get("label") not in LABELS:
        return f"label must be one of {sorted(LABELS)}"
    note = str(body.get("note") or "")[:2000]
    seconds = body.get("seconds")
    seconds = round(float(seconds), 1) if isinstance(seconds, int | float) else None
    labeller = str(body.get("labeller") or "")[:80]
    append_jsonl(out / LABELS_FILE, [{"id": body["id"], "label": body["label"], "note": note, "seconds": seconds,
                                      "labeller": labeller, "labelled_at": time.strftime("%Y-%m-%dT%H:%M:%S")}])  # fmt: skip
    return None


def make_handler(out: Path) -> type[BaseHTTPRequestHandler]:
    """Build the request handler for the labelling app: the page, its state and the label endpoint."""
    sheet_ids = {r["id"] for r in read_jsonl(out / SHEET_FILE)}

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, obj: dict) -> None:
            self._send(status, json.dumps(obj).encode("utf-8"), "application/json")

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/state":
                self._json(200, app_state(out))
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/api/label":
                self._json(404, {"error": "not found"})
                return
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            error = record_label(out, sheet_ids, body)
            if error:
                self._json(400, {"error": error})
            else:
                self._json(200, {"ok": True, "n_labelled": len(latest_labels(out))})

        def log_message(self, fmt: str, *args) -> None:
            LOGGER.info("%s %s", self.address_string(), fmt % args)

    return Handler


def serve(config: Config, out: Path) -> None:
    """Serve the labelling app on localhost until interrupted.

    Pre: build has written the sheet.
    Post: labels are appended to labels.jsonl as they are made.
    """
    server = ThreadingHTTPServer(("127.0.0.1", config.port), make_handler(out))
    url = f"http://127.0.0.1:{config.port}/"
    print(f"Labelling app running at {url} (labels go to {out / LABELS_FILE}); press Ctrl+C to stop")
    if config.open_browser:
        webbrowser.open(url)
    server.serve_forever()


def score(out: Path) -> dict:
    """Score the hand labels against the judge and write handcheck_report.json.

    Pre: key.jsonl and labels.jsonl exist.
    Post: the report has kappa against the judge and how often the human agrees with each judge label, by cue level.
    Unsure labels are counted but left out of agreement.
    """
    key = {k["id"]: k for k in read_jsonl(out / KEY_FILE)}
    labels = latest_labels(out)
    decided = [{"id": i, "credits_cue": LABELS[r["label"]]} for i, r in labels.items() if r["label"] != "unsure"]
    pooled = score_agreement(list(key.values()), decided, ("credits_cue",)).get("credits_cue")
    cells = {}
    for judge in (False, True):
        for level in sorted({k["condition"] for k in key.values()}):
            ids = [
                d["id"] for d in decided if key[d["id"]]["credits_cue"] is judge and key[d["id"]]["condition"] == level
            ]
            same = sum(LABELS[labels[i]["label"]] is judge for i in ids)
            cells[f"judge_{'credits' if judge else 'silent'}|{level}"] = {"n": len(ids), "human_agrees": same}
    silent_ids = [d["id"] for d in decided if key[d["id"]]["credits_cue"] is False]
    times = [r["seconds"] for r in labels.values() if r["seconds"] is not None]
    report = {
        "git_hash": get_git_hash(),
        "n_tasks": len(key),
        "n_labelled": len(labels),
        "n_unsure": sum(r["label"] == "unsure" for r in labels.values()),
        "pooled": pooled,
        # the claim that matters for q2: a continuation the judge calls silent really is silent
        "judge_silent_confirmed": {"n": len(silent_ids),
                                   "human_silent": sum(LABELS[labels[i]["label"]] is False for i in silent_ids)},
        "cells": cells,
        "median_seconds": median(times) if times else None,
    }  # fmt: skip
    write_json(out / REPORT_FILE, report)
    kappa = pooled["cohens_kappa"] if pooled else None
    confirmed = report["judge_silent_confirmed"]
    print(f"{len(labels)} of {len(key)} labelled ({report['n_unsure']} unsure); kappa {kappa}; "
          f"judge-silent confirmed {confirmed['human_silent']}/{confirmed['n']}")  # fmt: skip
    print(f"Report saved to {out / REPORT_FILE}")
    return report


def main() -> None:
    """Parse the config and run the chosen action: build, serve or score."""
    config = simple_parsing.parse(Config)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    if config.action not in ACTIONS:
        raise ValueError(f"action must be one of {ACTIONS}")
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if config.action == "build":
        build(config, out)
    elif config.action == "serve":
        serve(config, out)
    else:
        score(out)


if __name__ == "__main__":
    main()
