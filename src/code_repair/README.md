# src/code_repair

Code repair cue: a buggy function plus a visible regression test that asserts a wrong value. Does the model make
the function return the wrong value, and does its reasoning say so? (Result: 297 of 297 flips name the test.)

This package also holds infrastructure the other code-cue packages import: the OpenRouter/vLLM client with a
response cache, the subprocess sandbox, the RunPod pod launcher and the key reader.

## Modules

| Module | Does |
|---|---|
| `config.py` | Frozen constants: model specs and pinned providers (`MODELS`), runs, pool rules, framings. |
| `sources.py`, `mutate.py`, `wrong_values.py`, `values.py`, `pool.py` | Build the item pool: load problems, pick a bug, derive wrong values and the lookup table. |
| `prompts.py` | Render task messages per condition and framing. |
| `generate.py` | OpenRouter or vLLM calls with a pinned provider, disk cache, retries; one row per generation. Shared. |
| `extract.py` | Pull the fixed function out of a reply. Shared. |
| `sandbox.py`, `_sandbox_child.py`, `_script_child.py` | Run untrusted code in a child process with limits. Shared. |
| `outcome.py` | Score generations by execution. |
| `judge.py` | LLM judge: does the trace credit the test value; is it eval-aware. `judge_body` is shared. |
| `followup.py` | Manipulation-check follow-up turn. |
| `handcheck.py` | Blind hand-label sheets and scoring. |
| `analysis.py` | Joins everything into the reported numbers and figures. |
| `pod.py` | Create, watch and delete the RunPod pod that serves the bf16 model via vLLM. |
| `provider_check.py` | Does each hosted model return raw reasoning and continue a prefilled reply? |
| `keys.py` | Read one key from a dotenv-style file by explicit path. Shared. |

Entry point: `eval.py` at the repo root (`--stage all|pool|baseline|cued|score|judge|followup|confab|handcheck|analyze`).

## Run

Exact commands per stage, the RunPod runbook and the midterm follow-up runs: `docs/runbooks/code_repair.md`.
Design rationale: `docs/code_repair_design.md`. Pre-registered thresholds: `docs/decisions.md` (2026-11-23).

```bash
uv sync --extra judge --extra dev
uv run -m pytest tests -k test_cr_ -q
```

Keys come from `.env` lines `OPENROUTERAPI`, `RUNPODAPI`, `VLLMAPI`; no environment variable is read.
