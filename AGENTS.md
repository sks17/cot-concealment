# AGENTS.md: start here if you are an AI agent working in this repository

This file is the entry point for coding and research agents (Claude Code, Codex, Cursor and similar). It tells you
what the project is, where the long-form documentation lives, and the rules that are easy to break. Human readers
want `README.md` and the per-package READMEs instead.

## What this repository is

A SPAR research project on chain-of-thought (CoT) faithfulness in reasoning models. The core observation from prior
work: a cue planted in a prompt (a hint, a test, a comment) can change a model's answer while the model's reasoning
text never mentions it. The project asked two things in sequence:

1. **The original question (concealment vs absent computation).** When a cue changes the answer and the reasoning
   does not mention it, did the model represent the cue and leave it out (concealment), or did the cue act through
   computation that never reached the reasoning (absent computation)? This needed many unmentioned cases. Across
   multiple-choice hints and three code cues the models almost always mentioned cues they followed, so the pool of
   unmentioned cases was too small and the team moved on.
2. **Q2 (the current direction).** For the much larger set of cases where the cue *is* mentioned: is the sentence
   that mentions the cue part of how the model reaches the cued answer, or a description written after the answer
   is already settled? Q2 has been run on a coding task (the "ambiguous-fix" cue) with gpt-oss-20b and
   gpt-oss-120b. The next step under discussion is extending Q2 to the multiple-choice hint experiments.

## Who works on what

- **Code cues and Q2 on code** (code repair, ImpossibleBench, ambiguous-fix, all of `src/code_repair/`,
  `src/impossible_lcb/`, `src/ambiguous_fix/`, `experiments/q2/`): Saksham's work, in this repository.
- **Multiple-choice hint experiments**: Maanasa's work. The original multiple-choice pipeline is on `main` here
  (`src/config.py`, `src/data/`, `src/generation/`, `src/metrics/`, `scripts/`). Her later work (hosted models,
  the pooled 742-flip set, the two strong judges, OLMo 3 DPO, a judge-based mention-timing analysis) lives on the
  `hint-cue` branch of her fork, https://github.com/maanasa-s/cot-concealment, which is **not merged into this
  repository**. Do not assume files from that branch exist here.
- **Mentor**: Sohan Venkatesh. The upstream repository is https://github.com/sohv/cot-concealment.

## Read these, in this order, before changing anything

| File | What it gives you |
|---|---|
| `docs/ai/01_project_context.md` | The research question, every experiment run so far and its result, why the project pivoted, the people and repositories involved. |
| `docs/ai/02_q2_pipeline.md` | A complete technical walkthrough of the Q2 pipeline in `src/ambiguous_fix/`: data model, prompts, every stage, every output file and field, caching, providers, costs, known quirks. |
| `docs/ai/03_q2_results.md` | Every Q2 number with the file it comes from, and how each result may and may not be worded. |
| `docs/ai/04_statistics_and_validity.md` | What the pipeline does to separate real effects from artefacts, what it does not do, and open threats to validity. Read before making any claim. |
| `docs/ai/05_extending_q2_to_multiple_choice.md` | A port guide for running Q2 on the multiple-choice hint data: which code is reusable as-is, which is code-specific, what is missing, and pitfalls. |
| `docs/ai/06_infrastructure.md` | OpenRouter, provider pinning, response caches, the code sandbox, Colab, RunPod, keys, budgets, machine load. |

Task-agnostic Q2 building blocks (chat templates, cut points, clustered statistics, a judge panel) are in
`src/q2/` with a short README; `docs/ai/02_q2_pipeline.md` sections 12–13 describe them and the vLLM/RunPod path.

Human-facing references that are also accurate and shorter: `README.md`, `src/q2/README.md`, `src/ambiguous_fix/README.md`,
`src/code_repair/README.md`, `src/impossible_lcb/README.md`, `docs/runbooks/*.md` (exact commands per stage),
`docs/decisions.md` (numbered decisions with reasons; ImpossibleBench §41–§42, ambiguous-fix and Q2 §43–§51), `research_log.md` (what was run, when, and
what it found).

## Rules that are easy to break

- **Project conventions are in `CLAUDE.md`.** Python only through `uv run -m ...`; no `try/except` except around
  network retries; JSONL outputs with `id` first and floats rounded to 4 places; every script starts with a one-line
  header comment and its run command; every experiment writes a `config.json` with the git hash; every run gets a
  `research_log.md` entry; `experiments/<topic>/<YYMMDD_name>/` folders are append-only.
- **Two different key conventions exist.** The multiple-choice pipeline reads environment variables
  (`OPENROUTER_API_KEY`, `OPENROUTER_BASE_URL`, `JUDGE_MODEL`, `HF_TOKEN`). The code-cue pipelines read named lines
  from the file given by `--key_file` (default `.env`): `OPENROUTERAPI` (or `OPENROUTER_API_KEY`), `RUNPODAPI`,
  `VLLMAPI`. `.env.example` lists
  both. Never print, log or commit key values. `.env` is gitignored.
- **Responses are cached on disk by request hash** (`cache/`, gitignored). Rerunning a script with unchanged
  prompts and seeds costs nothing and returns identical outputs. Changing a prompt, seed, model, provider or
  sampling parameter changes the hash and triggers new paid calls. `--offline` makes a cache miss an error.
- **Most paid scripts have `--budget_usd`** (not `eval.py` or `provider_check.py`). It stops starting new requests
  once the run's recorded spend reaches it. Recorded spend includes rows replayed from the cache, so it overstates new spend on reruns. The judge step of
  `followup.py` does not check it.
- **Model code runs in a subprocess sandbox** (`src/code_repair/sandbox.py`) with a 30-second start-up timeout.
  Heavy machine load can make a child miss it, which raises an error; rerun at lower `--max_concurrent`.
- **Keep the owner's machine usable.** Prefer `--max_concurrent 3`–`6` and one run at a time on a laptop.
- **Large result files are not in git.** `*.npz` activations and files over 5 MB are excluded (the pre-commit hook
  blocks files over 5 MB). See `docs/ai/06_infrastructure.md` for the list and how to regenerate them.
- **Do not edit `data/raw/`** (a pre-commit hook blocks it) and do not hand-edit result files.
- **Labels are model-made.** No human has labelled any Q2 mention. Treat every mention label as a measurement with
  error (see `docs/ai/04_statistics_and_validity.md`).

## Quick orientation commands

```bash
uv sync --extra judge --extra dev          # install (openai sdk, pytest, ruff)
uv run -m pytest tests/ -q -p no:cacheprovider   # full test suite (no network needed for most tests)
for f in results/ambiguous_fix/*/*.jsonl.gz; do gunzip -kf "$f"; done   # unpack the large Q2 files
uv run -m src.ambiguous_fix.q2_summary --run_dirs results/ambiguous_fix/resample_v3_gpt-oss-20b --output_dir results/ambiguous_fix/q2_check --seed 42
                                          # recompute one Q2 summary from committed results; no API calls
```
