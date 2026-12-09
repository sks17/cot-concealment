# src/ambiguous_fix

The ambiguous-fix cue and the Q2 pipeline: when a model mentions a cue it followed, is that sentence part of the
decision or written after it?

An item is a broken function with one open choice and two valid fixes, A and B. The model's default comes from a
no-cue baseline; a cue (a test, a comment, or three sibling functions) points to the other fix. Fixes are
classified by running them, not by a judge.

## Flow

```
items.py ──> run.py ──> followup.py ──> resample.py (resample | early_answer) ──> q2_summary.py
             (fixes)    (credit judge)   (cut at the mention, continue / force)    (clustered rates)
                                                         ├──> panel.py  (judge panel on continuations and kept prefixes)
                                                         └──> judge2.py (round-3 second judge, kept as the record)
items.py ──> probe_colab.py / probe_pod.py ──> probe_analysis.py   (last-prompt-token probes)
```

## Modules

| Module | Does |
|---|---|
| `items.py` | `Item`/`Option` models, 15 hand-written items, loads 47 generated ones; `ITEM_SETS`. |
| `run.py` | Samples fixes (baseline, 3 cue levels, control), classifies by execution, picks cue targets. |
| `followup.py` | Asks why; gpt-4.1-mini judges whether reasoning and answer credit the cue. |
| `resample.py` | Cuts cue-crediting traces at the first mention; continues or forces the answer. gpt-oss via OpenRouter, or any model with a template in `src/q2/templates.py` served by our vLLM pod (`--vllm_base_url`). |
| `q2_summary.py` | Item-clustered bootstrap rates and paired before/after contrasts; figures. |
| `panel.py` | Judge panel (`src/q2/judges.py`) on continuations and on the reasoning kept before each mention cut; feeds `q2_summary.py --panel_dir`. |
| `judge2.py` | The round-3 second judge (Claude Haiku 5.5), kept to reproduce §51; new work uses `panel.py`. |
| `probe_colab.py`, `probe_pod.py`, `probe_pilot.py` | Answers plus last-prompt-token activations (Colab, RunPod, local). |
| `probe_analysis.py` | Leave-one-item-out ridge probes with controls. |
| `generate_items.py` | Drafts items from `themes.jsonl`; keeps those that pass execution checks. |
| `handcheck.py`, `static/` | Localhost app for blind human labels (no labels collected yet). |
| `plot.py` | Move and mention rates per cue level. |

## Run

The reported results come from `experiments/q2/261207_pool_v2/` (scripts 1–5). Per-stage flags, inputs and outputs:
`docs/runbooks/ambiguous_fix.md`.

```bash
bash experiments/q2/261207_pool_v2/1_behaviour.sh          # run.py + followup.py + plot.py on 62 items
MAXC=3 bash experiments/q2/261207_pool_v2/4_controls.sh    # resampling, forced answers, summary
bash experiments/q2/261207_pool_v2/5_judge2.sh             # second judge
bash experiments/q2/261209_qwen_runpod/run.sh smoke        # the same pipeline on Qwen3.8 27B on a RunPod pod
```

## Things to know

- Keys: an `OPENROUTERAPI=` or `OPENROUTER_API_KEY=` line in `.env`; `VLLMAPI` and `RUNPODAPI` for the pod.
- Responses are cached by request hash under `cache/`; reruns with unchanged prompts are free.
- `resample.py` renders gpt-oss's harmony format by hand for OpenRouter; for a vLLM-served model the server renders
  its own chat template (`ServerPrompts`, cached in `cache/ambiguous_fix/resample/server_prompts.json`).
  `--judge_model none` skips the inline credit judge when `panel.py` will label the continuations.
- Mention labels are model-made (gpt-4.1-mini credit judge, the judge panel, a keyword check); none are
  human-checked.
- Large result files are committed as `.jsonl.gz`; unpack before rerunning summaries.

Long-form docs for agents: `AGENTS.md` and `docs/ai/`.
