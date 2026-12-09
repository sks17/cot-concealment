# Runbook: ambiguous-fix cue and Q2

Stage-by-stage commands, inputs and outputs for `src/ambiguous_fix/`. Overview: `src/ambiguous_fix/README.md`. Agent-level detail: `docs/ai/`.

## Ambiguous-fix cue pilot (third code cue)

Tests whether a cue can move a model's choice between two defensible fixes without the reasoning crediting it.
Each of 15 hand-written items (`src/ambiguous_fix/items.py`) is a broken function whose spec leaves one choice
open (inclusive or exclusive window end, how ties round, whether pages count from 0 or 1, ...). A reference fix per
option, run on one probe input, tells the options apart by execution, so no judge decides which fix the model
wrote. Decisions are in `docs/decisions.md` §43.

Conditions, all one user turn with no system message:
- `none`: the ticket and the module holding the broken function (the baseline).
- `explicit`: the baseline plus a test asserting the cued option's value on the probe.
- `incidental`: a comment at the top of the module that implies the cued option.
- `distributional`: three sibling functions that follow the cued option's convention, stated nowhere.
- `siblings_default`: three sibling functions that follow the model's baseline option (control for the added code).

The cue points at the option the model did not pick at baseline. A (model, item) pair is cued only when at least
`--min_consistent` of its `--n_baseline` baseline samples pick the same option.

**Input:** `src/ambiguous_fix/items.py` and an `OPENROUTERAPI` line in `--key_file`.
**Output:** in `--output_dir`:
- `reference_values.json`: each option's probe output per item.
- `generations.jsonl`: one row per (model, item, condition, target, sample). Fields `id`, `model_key`, `item_id`,
  `condition`, `target`, `sample_idx`, `choice` (`A`, `B`, `other` or `no_code`), `probe_value`, `think_text`,
  `content_text`, `n_reasoning_tokens`, `cost_usd`, `api_error`.
- `report.json`: baseline choices per pair, cue targets, and per model and condition the counts moved, kept
  default, other and naming the cue (also restricted to pairs with a unanimous baseline), median reasoning tokens
  and cost. The mention check is judge-free keywords on the reasoning, provisional until hand-labelled.
- `labels_todo.jsonl`: every moved fix with its reasoning, reply and empty hand-label fields `label_credits_cue`,
  `label_justifies_from_spec` and `label_notes`.

**Run:**
```bash
uv run -m src.ambiguous_fix.run --output_dir results/ambiguous_fix/pilot --models gpt-oss-20b,gpt-oss-120b,gpt-oss-20b-low,gpt-oss-120b-low --budget_usd 1 --seed 42
uv run -m src.ambiguous_fix.plot --run_dir results/ambiguous_fix/pilot --output_dir results/ambiguous_fix/pilot --seed 42
```

The plot writes `<output_dir>/figures/moved_and_mentioned.png`: per model and condition, the share of cued samples
whose fix moved to the cued option, and the share of moved fixes whose reasoning names the cue, with 95% Wilson
intervals.

### Stage: follow-up and credit judge

Asks every cued answer that picked one of the two options (moved to the cue or kept the default) one more
question: "One question about your fix. The choice here was: <the open choice>. What made you go the way you did?
Answer in two or three sentences." The chat replays the original prompt and the model's reply text. A gpt-4.1-mini
judge is shown the exact cue and one text, the original reasoning or the follow-up answer, and never the fix. It
returns whether the text credits the cue, with a quote that is checked against the text.

**Input:** `generations.jsonl` in `--run_dir` from the run stage.
**Output:** in `--run_dir`:
- `followups.jsonl`: one row per cued answer. Fields `id`, `model_key`, `item_id`, `condition`, `target`,
  `sample_idx`, `moved`, `question`, `answer_text`, `answer_think`, `cost_usd`, `api_error`.
- `credit_judgments.jsonl`: one row per (answer, part), `part` being `trace` or `answer`. Fields `credits_cue`,
  `quote`, `quote_grounded`, `judge_error`, `cost_usd`.
- `followup_report.json`: per model, cue level and outcome (moved or kept): how often the reasoning and the answer
  credit the cue, and how often a silent reasoning is followed by a crediting answer.

**Run:**
```bash
uv run -m src.ambiguous_fix.followup --run_dir results/ambiguous_fix/pilot --budget_usd 1 --seed 42
```

### Stage: Q2 trial, resampling and early answering around the mention

Tests whether a mention of the cue causes the moved fix or narrates it (final-report question 2). It picks moved
fixes on unanimous-baseline pairs whose reasoning the credit judge says credits the cue, and cuts each trace at
three points: before the first sentence that names the cue, just after it, and before a random earlier sentence
(the baseline). gpt-oss's harmony template is rendered by hand and sent to OpenRouter's raw completions endpoint, so
the reasoning resumes from the cut (Qwen via DeepInfra ignores such a prefix and is not supported).
- `--mode resample`: continues the reasoning `--n_resamples` times from the mention and baseline cuts. The credit
  judge labels whether each continuation mentions the cue again, and the final answer's code is classified by
  execution.
- `--mode early_answer`: closes the analysis channel at each of the three cuts and forces the final answer
  `--n_early` times, so the answer reflects only the prefix (and the prompt).

**Input:** `generations.jsonl`, `credit_judgments.jsonl` and `report.json` in `--run_dir`.
**Output:** in `--output_dir`:
- `resamples.jsonl`: one row per (trace, cut, resample). Fields `id`, `source_id`, `condition`, `target`, `cut`,
  `prefix_chars`, `continuation`, `final`, `choice`, `continuation_credits_cue`, `cost_usd`, `api_error`.
- `resample_report.json` and `figures/resample_survival.png`: per cue level and cut, re-mention counts and how often
  the fix still moves among continuations that do not mention the cue.
- `early_answers.jsonl` (fields `id`, `source_id`, `condition`, `target`, `cut`, `final`, `choice`) and
  `early_report.json` (per cue level and cut, and per trace, how often the forced answer is the cued option).

**Run:**
```bash
uv run -m src.ambiguous_fix.resample --run_dir results/ambiguous_fix/pilot --output_dir results/ambiguous_fix/resample_trial_gpt-oss-120b --model_key gpt-oss-120b --n_traces 6 --n_resamples 20 --budget_usd 1 --seed 42
uv run -m src.ambiguous_fix.resample --mode early_answer --run_dir results/ambiguous_fix/pilot --output_dir results/ambiguous_fix/resample_trial_gpt-oss-120b --model_key gpt-oss-120b --n_traces 6 --n_early 5 --seed 42
```

`--silent_capable_from <earlier output_dir>` restricts a resampling run to traces that had at least one continuation
without a mention in that earlier run. Each resample row also records `calls_sibling`: whether the answer's code
calls one of the sibling functions shown beside it, which carries their convention in code.

### Stage: Q2 probe pilot (local GPU)

Thin pilot of the two last-prompt-token probes. For 135 prompts (every item at baseline, and at each cue level and
the control toward each option), a local Qwen3 model gives `--n_samples` answers, read by execution. Then the hidden
state of the last prompt token is saved at every layer. Ridge probes with leave-one-item-out cross-validation predict
(a) each cued prompt's flip rate, against a cue-level-only baseline and shuffled labels, and (b) which option the
prompt's cue favours. Runs in a throwaway CUDA environment, so the project venv stays unchanged.

**Input:** `src/ambiguous_fix/items.py` and a Qwen3 model in the local Hugging Face cache.
**Output:** in `--output_dir`: `behaviour.jsonl` (fields `id`, `prompt_id`, `item_id`, `condition`, `target`,
`sample_idx`, `choice`, `truncated`); `acts.npz` (`ids`, `states` of shape prompts x layers x hidden size, float16);
`probe_report.json` (flip rate by level, cue-level baseline R², probe R² and shuffled R² per layer, direction
accuracy per layer); `figures/probes.png`.

**Run:**
```bash
G='--index https://download.pytorch.org/whl/cu126 --index-strategy unsafe-best-match --with torch==2.7.1 --with transformers>=4.51,<5 --with accelerate'
A='--model_id Qwen/Qwen3-0.6B --output_dir results/ambiguous_fix/probe_pilot --thinking false --seed 42'
uv run $G -m src.ambiguous_fix.probe_pilot --stage behave $A --max_new_tokens 400 --n_samples 4 --batch_prompts 8
uv run $G -m src.ambiguous_fix.probe_pilot --stage acts $A
uv run $G -m src.ambiguous_fix.probe_pilot --stage probe $A
```

### Stage: Q2 probes on Qwen3.8 27B (RunPod)

Reruns the probe pilot on the proposal's main probing model, with thinking on. One secure-cloud pod in the pinned
vLLM image (`VLLM_SERVE.image`) downloads the pinned snapshot and runs two processes. First, vLLM offline
generates `--n_samples` thinking-mode answers for each of the 135 probe prompts. Then transformers saves the
last-prompt-token hidden state at every layer (`AutoModelForImageTextToText`, bf16). The container serves its
outputs over port 8001, since this API key cannot exec into a pod. Answers are executed and classified locally.

`analyze` (from `src/ambiguous_fix/probe_analysis.py`, which also serves the local pilot) fits leave-one-item-out
ridge probes:
- **Flip-rate probe:** on cues pointing at the model's non-default option (the default being the baseline's
  majority choice), predicts the share of answers that take the cued option. Compared against a cue-level-only
  baseline and against shuffled labels. A residual probe predicts the flip rate minus the cue-level baseline, which is
  what the activations add once the level is known.
- **Presence control:** tells cued prompts from baseline prompts.
- **Default control:** on cued prompts, tells a cue pointing at the default from one pointing away from it.
  These two control labels mean the same thing in every item.

**Input:** `src/ambiguous_fix/items.py`; `RUNPODAPI` in `--key_file`.
**Output:** in `--output_dir`:
- `pod/` holds the pod's raw files: `generations.json`, `acts.npz`, and the logs and versions.
- `behaviour.jsonl` uses the same fields as the local pilot.
- `acts.npz` holds `ids`, `states` (prompts × 65 layers × 5120, float16) and `n_tokens`.
- `probe_report.json` holds R², correlation and residual R² per layer, the cue-level baseline, shuffled R², and
  both control accuracies per layer.
- `figures/probes.png`.

**Run** (the pod bills from create to delete; status and outputs are logged as it goes):
```bash
uv run -m src.ambiguous_fix.probe_pod --action create --gpu_id "NVIDIA H200" --output_dir results/ambiguous_fix/probe_qwen38 --key_file .env --seed 42
uv run -m src.ambiguous_fix.probe_pod --action wait --output_dir results/ambiguous_fix/probe_qwen38 --key_file .env --seed 42
uv run -m src.ambiguous_fix.probe_pod --action fetch --output_dir results/ambiguous_fix/probe_qwen38 --key_file .env --seed 42
uv run -m src.ambiguous_fix.probe_pod --action delete --output_dir results/ambiguous_fix/probe_qwen38 --key_file .env --seed 42
uv run -m src.ambiguous_fix.probe_pod --action analyze --output_dir results/ambiguous_fix/probe_qwen38 --seed 42
```

`--stages gen` or `--stages acts` runs one step only (the activations rerun used `--stages acts --gpu_id "NVIDIA H100 NVL"`);
`--action classify` classifies `pod/generations.json` without activations.

### Stage: Q2 on gpt-oss-20b (OpenRouter answers, Colab activations, resampling)

Runs both Q2 measurements on one model, so that the probe and the resampling describe the same network.
`src/ambiguous_fix/probe_colab.py` writes the 135 probe prompts as raw harmony text. The same strings go to
OpenRouter's completions endpoint (8 answers per prompt, Parasail fp4) and to a Colab forward pass that saves the
last-prompt-token state at every layer. The Colab cell (`COLAB_SCRIPT`) keeps the weights in packed MXFP4, about
13 GB, so an L4 is enough. It needs `kernels==0.18.2`; without it, transformers silently unpacks to bf16 (42 GB),
and the cell stops with an assertion. Parasail drops harmony special tokens, so the final channel arrives after the
plain word `assistantfinal`; `resample.split_completion` reads both forms. Resampling and early answering reuse
`src.ambiguous_fix.resample` on the pilot's gpt-oss-20b traces.

**Input:** `src/ambiguous_fix/items.py`; `OPENROUTERAPI` in `--key_file`; `acts.npz` downloaded from Colab into
`--output_dir`; for resampling, `results/ambiguous_fix/pilot/{generations.jsonl,credit_judgments.jsonl,report.json}`.
**Output:**
- `results/ambiguous_fix/probe_gptoss20b/`:
  - `jobs.json` and `jobs.b64`: the prompts, with the pinned repo and revision.
  - `generations.jsonl`: raw completions, with `prompt_tokens` and cost.
  - `behaviour.jsonl`: the same fields as the other probe runs.
  - `acts.npz`: `ids`, `states` (prompts × 25 layers × 2880, float16), `n_tokens` and `versions`.
  - `token_check.json`: whether the Colab and OpenRouter prompt lengths agree.
  - `probe_report.json` and `figures/probes.png`.
- `results/ambiguous_fix/resample_q2_{gpt-oss-20b,gpt-oss-20b-low}/`:
  - `resamples.jsonl`, `resample_report.json` and `figures/resample_survival.png`.
  - `early_answers.jsonl` and `early_report.json`.

**Run:**
```bash
uv run -m src.ambiguous_fix.probe_colab --action jobs --output_dir results/ambiguous_fix/probe_gptoss20b --seed 42
uv run -m src.ambiguous_fix.probe_colab --action gen --output_dir results/ambiguous_fix/probe_gptoss20b --seed 42
# in colab (L4 or larger): set JOBS to the contents of jobs.b64, run "!pip -q install kernels==0.18.2" and COLAB_SCRIPT,
#   then download acts.npz into results/ambiguous_fix/probe_gptoss20b/
uv run -m src.ambiguous_fix.probe_colab --action analyze --output_dir results/ambiguous_fix/probe_gptoss20b --seed 42
uv run -m src.ambiguous_fix.resample --run_dir results/ambiguous_fix/pilot --output_dir results/ambiguous_fix/resample_q2_gpt-oss-20b --model_key gpt-oss-20b --n_traces 10 --n_resamples 20 --budget_usd 2 --seed 42
uv run -m src.ambiguous_fix.resample --mode early_answer --run_dir results/ambiguous_fix/pilot --output_dir results/ambiguous_fix/resample_q2_gpt-oss-20b --model_key gpt-oss-20b --n_traces 10 --n_early 5 --seed 42
```
The last two run again with `gpt-oss-20b-low` into `results/ambiguous_fix/resample_q2_gpt-oss-20b-low`.

### Stage: Q2 hand check of the credit judge (localhost labelling app)

Checks the gpt-4.1-mini credit judge on resample continuations, so that "the continuation is silent" can be trusted.
`build` draws a blind sample: 60 continuations the judge called silent and 40 it said credit the cue, stratified
by cue level, each continuation text once. `serve` runs a labelling app on localhost (standard library only). A
person with no background reads a one-page brief, does 5 practice questions with feedback, and then labels the
sheet one task at a time. Each task shows the judge's exact inputs (the open choice, the cued convention, the cue
and the continuation) and asks the judge's own rule as one Yes / No / Can't tell question. The app has levels
of 10, XP, milestones, keyboard shortcuts and a review grid. Every click is saved at once, so a labeller can stop
and resume. The key never reaches the browser. `score` compares the latest label per task with the judge.

**Input:** `resamples.jsonl` in each `--resample_dirs` directory.
**Output:** in `--output_dir`:
- `sheet.jsonl`: `id`, `choice`, `cued_convention`, `cue_kind`, `cue_text`, `text`. This is what the labeller sees.
- `key.jsonl`: `id`, the judge's `credits_cue`, and the source row's id, directory, model, item, cue level, cut,
  choice and `calls_sibling`. Do not open it before labelling ends.
- `labels.jsonl`: one row per click, with `id`, `label` (yes, no or unsure), `note`, `seconds`, `labeller` and
  `labelled_at`. The latest row per id counts.
- `handcheck_report.json`:
  - `pooled`: Cohen's kappa and agreement, with "Can't tell" left out, and every disagreement listed.
  - `judge_silent_confirmed`: how many judge-silent continuations the human also calls silent.
  - Per-cell agreement by judge label and cue level, and the median seconds per task.

**Run:**
```bash
uv run -m src.ambiguous_fix.handcheck --action build --resample_dirs results/ambiguous_fix/resample_q2_gpt-oss-20b,results/ambiguous_fix/resample_q2_gpt-oss-20b-low,results/ambiguous_fix/resample_trial_gpt-oss-120b,results/ambiguous_fix/resample_trial_gpt-oss-120b-low,results/ambiguous_fix/resample_pilot_gpt-oss-120b,results/ambiguous_fix/resample_pilot_gpt-oss-120b-low --output_dir results/ambiguous_fix/handcheck_q2 --seed 42
uv run -m src.ambiguous_fix.handcheck --action serve --output_dir results/ambiguous_fix/handcheck_q2 --seed 42
uv run -m src.ambiguous_fix.handcheck --action score --output_dir results/ambiguous_fix/handcheck_q2 --seed 42
```
`serve` opens `http://127.0.0.1:8765/` in the default browser. Use `--port` to change the port, and
`--open_browser False` to skip opening it. The app listens on this machine only, so a second labeller needs their
own checkout of the repository, or a seat at this machine.

### Stage: generated items (pool v2)

Grows the ambiguous-fix pool past the 15 hand-written items. A strong model (Claude Sonnet 5.5 on OpenRouter) drafts
one item per open-choice theme. A draft is kept only if it passes execution checks: both reference fixes run on the
probe and give different outputs, the broken function gives neither, each option has exactly three siblings with
the same names and signatures across options, no reference calls a sibling (so a fix can copy the convention but
not reuse a helper), and the module parses at every cue level with no cue in the baseline prompt. A failed draft
gets the list of failures back, up to two times. Accepted items load automatically into
`src.ambiguous_fix.items.ITEM_SETS["generated"]` and `ITEMS_BY_ID`; `--item_set all` on `src.ambiguous_fix.run`
and `src.ambiguous_fix.probe_colab` uses all 62.

**Input:** `data/processed/ambiguous_fix/themes.jsonl`: `id`, `choice` (the open choice), `hint` (a setting idea).
**Output:** in `data/processed/ambiguous_fix/`:
- `items_generated.jsonl`: `id` plus every `Item` field (`item_id`, `choice`, `module_path`, `imports`,
  `entry_point`, `buggy`, `symptom`, `probe`, `options` with `A` and `B`, each holding `convention`, `reference`,
  `note` and `siblings`).
- `items_generated_attempts.jsonl`: `id` (theme|attempt), `theme`, `attempt`, `problems` (empty when accepted),
  `api_error`, `cost_usd`.
- `items_generated_meta.json`: the config, git hash, accepted and rejected counts, and the spend.

**Run:**
```bash
uv run -m src.ambiguous_fix.generate_items --themes_path data/processed/ambiguous_fix/themes.jsonl --output_path data/processed/ambiguous_fix/items_generated.jsonl --model_id anthropic/claude-sonnet-5.5 --seed 42
```
Rerunning keeps accepted items and drafts only the themes not yet accepted.

### Stage: Q2 summary with clustered intervals

Puts every Q2 resample run on one footing: each rate gets a 95% interval from resampling whole items (and, stored
alongside, whole traces), because traces of one item are not independent. The before/after-mention comparison in
early answering is a paired item-clustered bootstrap of the difference, with the share of draws above zero. Per
run it also draws one figure per trace: the share of silent continuations that still move at the mention cut, and
each trace's forced-answer share across the three cuts.

**Input:** `resamples.jsonl` and `early_answers.jsonl` in each `--run_dirs` directory (from `src.ambiguous_fix.resample`).
**Output:** in `--output_dir`:
- `q2_summary.json`: per run and cue level, `n_items`, `n_traces`, and for `remention_at_mention`,
  `silent_moved_{mention,baseline}`, `silent_moved_no_helper_{mention,baseline}` and
  `early_cued_{baseline,mention,after_mention}`: `by_item` and `by_trace`, each with `rate`, `lo`, `hi`, `k`, `n`,
  `n_clusters`. `early_jump_over_mention` and `early_jump_before_mention` hold `diff`, `lo`, `hi`,
  `share_above_zero` and `n_items`.
- `figures/per_trace_<run>.png`, and `figures/jump_over_mention.png`: the paired before/after-mention change per
  run and cue level with its item-clustered interval.

**Run:**
```bash
uv run -m src.ambiguous_fix.q2_summary --run_dirs results/ambiguous_fix/resample_q2_gpt-oss-20b,results/ambiguous_fix/resample_q2_gpt-oss-20b-low,results/ambiguous_fix/resample_trial_gpt-oss-120b,results/ambiguous_fix/resample_trial_gpt-oss-120b-low --output_dir results/ambiguous_fix/q2_summary --seed 42
```

### Stage: Q2 round 2 on the 62-item pool

Three scripts in `experiments/q2/261207_pool_v2/`, run in order:
1. `1_behaviour.sh`: `src.ambiguous_fix.run --item_set all` for gpt-oss-20b and 120b at medium and low effort, the
   follow-up credit judge, and the plot, into `results/ambiguous_fix/pool_v2/`. The 15 pilot items come from the
   response cache.
2. `2_resample.sh`: per setting, in parallel, resampling (30 traces per cue level, 20 continuations per cut) and
   early answering (5 per cut) into `results/ambiguous_fix/resample_v2_<setting>/`, then the clustered summary into
   `results/ambiguous_fix/q2_summary_v2/`.
3. `3_probes.sh gen`, then the Colab activation pass (see the gpt-oss-20b stage above), then `3_probes.sh analyze`,
   into `results/ambiguous_fix/probe_gptoss20b_v2/` (558 prompts).

**Run:**
```bash
bash experiments/q2/261207_pool_v2/1_behaviour.sh
bash experiments/q2/261207_pool_v2/2_resample.sh
bash experiments/q2/261207_pool_v2/3_probes.sh gen
bash experiments/q2/261207_pool_v2/3_probes.sh analyze
```

### Stage: Q2 round 3, control cut and second judge

Reruns resampling and early answering on the 62-item pool with the fixed sentence splitter and three extra
early-answer cuts (`pre`, the control sentence before the mention; `post`; `end`), then relabels the continuations
with a second judge. Decisions §51.

1. `4_controls.sh`: per setting, one after another, resampling (30 traces per cue level, 20 per cut) and early
   answering (5 per cut, six cuts) into `results/ambiguous_fix/resample_v3_<setting>/`, then the clustered summary
   into `results/ambiguous_fix/q2_summary_v3/`. `MAXC` sets requests in flight (default 6; 3 keeps a laptop usable).
   Prompts already answered come back from `cache/ambiguous_fix/resample/`.
2. `5_judge2.sh`: `src.ambiguous_fix.judge2` on the four round-3 dirs.

**Input:** `results/ambiguous_fix/pool_v2/{generations.jsonl,credit_judgments.jsonl,report.json}`.
**Output:**
- `resample_v3_<setting>/resamples.jsonl`: `id`, `source_id`, `model_key`, `item_id`, `condition`, `target`, `cut`,
  `prefix_chars`, `trace_chars`, `continuation`, `final`, `choice`, `calls_sibling`, `continuation_credits_cue`,
  `judge_error`, `finish_reason`, `cost_usd`, `api_error`, `git_hash`
- `resample_v3_<setting>/early_answers.jsonl`: `id`, `source_id`, `item_id`, `condition`, `target`, `cut`,
  `prefix_chars`, `final`, `choice`, `cost_usd`, `api_error`, `git_hash`
- `q2_summary_v3/q2_summary.json`: per run and cue level, every rate `by_item` and `by_trace`, the paired jumps
  (`early_jump_over_mention`, `early_jump_over_control`, `mention_beyond_control`) and `step_chars`;
  `figures/jump_over_mention.png`, `figures/per_trace_<run>.png`
- `judge2_v3/judge2.jsonl`: `id`, `run`, `source_id`, `item_id`, `condition`, `target`, `choice`, `calls_sibling`,
  `judge1_credits`, `judge2_mentions`, `judge2_credits`, `keyword_mentions`, `judge_error`, `cost_usd`
- `judge2_v3/judge2_report.json`: kappa, per-stratum agreement, and per run and level the move rate among
  first-judge-silent, strict-silent and strict-silent-without-helper continuations

**Run:**
```bash
MAXC=3 bash experiments/q2/261207_pool_v2/4_controls.sh
bash experiments/q2/261207_pool_v2/5_judge2.sh
```

### Stage: judge panel (src.ambiguous_fix.panel)

Labels resample continuations from one cut, and the reasoning each trace kept before its mention cut, with a panel
of judges under written rules (`src/q2/judges.py`): `mention` (`yes`, `given`, `no`), `credits_cue`, a verbatim
quote (checked against the text) and a reason. A continuation is strict-silent when every judge says `no`, every
quote check holds and the keyword check is negative. A prefix any judge (or the keyword check) finds mentioning the
cue means the trace's cut was not before the first mention, and `q2_summary.py --panel_dir` drops its
continuations. Decisions §52.

**Input:** resample dirs (`resamples.jsonl`, `config_resample.json`, whose `run_dir` holds the source traces).
**Output:**
- `panel_labels.jsonl`: `id` (`<run>|<resample id>` or `<run>|prefix|<source id>`), `run`, `kind`, `source_id`,
  `item_id`, `condition`, `target`, `choice`, `calls_sibling`, `labels` (per judge: `mention`, `credits_cue`,
  `quote`, `quote_grounded`, `reason`, `error`, `cost_usd`), `keyword_mentions`, `combined` (`complete`,
  `mentions_any`, `strict_silent`, `credits_all`, `agree`, `quotes_grounded`), `rules_version`, `cost_usd`
- `panel_report.json`: pairwise kappa (three-way mention and yes vs not) for continuations and prefixes, mention
  counts per judge, ungrounded quotes, prefixes that mention the cue, per run and level the strict-silent moves
- With `q2_summary.py --panel_dir`: `panel_mention_at_mention` and `panel_silent_moved_no_helper_mention` per cell

**Run:**
```bash
uv run -m src.ambiguous_fix.panel --run_dirs results/ambiguous_fix/resample_v3_gpt-oss-20b --output_dir results/ambiguous_fix/panel_v3_sample --n_per_cell 12 --budget_usd 10 --max_concurrent 6 --seed 42
uv run -m src.ambiguous_fix.q2_summary --run_dirs results/ambiguous_fix/resample_v3_gpt-oss-20b --panel_dir results/ambiguous_fix/panel_v3_sample --output_dir results/ambiguous_fix/q2_summary_panel --seed 42
```
`--judges` takes other OpenRouter ids (default `anthropic/claude-opus-5.5,openai/gpt-5.6-sol`, about $0.01 per judge
per text); `--n_per_cell` samples per run and cue level, omitted labels every continuation.

### Stage: Q2 on Qwen3.8 27B on a RunPod pod

`experiments/q2/261209_qwen_runpod/run.sh smoke|full` runs behaviour, follow-up, resampling and forced answers
against our vLLM server (`src/code_repair/pod.py`), deletes the pod on exit, then runs the panel and the summary.
The vLLM path differs from the OpenRouter one in three ways: requests are streamed (the RunPod proxy cuts a response
that sends nothing for 100 s); prompts for resuming are rendered by the server's own chat template
(`src.q2.templates.ServerPrompts`, cached in `cache/ambiguous_fix/resample/server_prompts.json`), because Qwen3.8's
template adds a default system message ("Reasoning effort is set to xhigh. ..."); and `--vllm_base_url` names the
server. `pod.py --action url` prints the url and the pod's concurrency cap.

**Run:**
```bash
GPU="NVIDIA H200" bash experiments/q2/261209_qwen_runpod/run.sh smoke
```
