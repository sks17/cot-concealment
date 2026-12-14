# experiments/q2/261215_validity

Validity round for Q2 (does a mentioned cue drive the moved fix, or is the mention written after the decision?). It
runs the item audit (E3), round 4 on gpt-oss with the no-cue comparators, the two-judge panel (E1), the blind stance
labels, the reasoning-cut probes (E4) and the full Qwen3.8 27B run (E2). Run the scripts from the repo root, in order.

## Assumptions

These scripts were written while the modules they call were being changed in parallel. The flag names come from the
modules' `Config` dataclasses as they stood on 2026-12-14; check them against the modules before a paid run.

- `src.ambiguous_fix.panel`: `--action label|specificity|sensitivity|report`, `--cut mention|baseline`,
  `--keyword_filter all|negative|positive_sample`, `--budget_usd` caps the fresh spend of one pass.
- `src.ambiguous_fix.resample`: `--mode resample|early_answer|early_transplant|early_replace|pending`.
  `early_answer` includes the `zero` cut (empty prefix). `--mode pending --pending_mode <mode>` prints, as its last
  stdout line, how many ids of that mode still have no successful row. `--sandbox_slots` caps sandboxed answer checks.
- `src.ambiguous_fix.run`: `--extra_controls` (bare flag) adds the default-pointing explicit and incidental cues and
  fresh no-cue samples; `--sandbox_slots` as above.
- `src.ambiguous_fix.stance`: writes `stance_labels.jsonl` with `run`, `source_id`, `cut`, `kind` and
  `stance_by_judge` (cued / default / none / no_prefix). `probe_cuts` reads it in that form.
- `src.ambiguous_fix.item_audit`: `--behaviour_report` maps item flags onto (model, item) pairs.
- `src.code_repair.pod --action url` prints `<base_url> <max_concurrent>`. `max_concurrent` is the value that
  `--action wait` records: min(max_num_seqs, kv cache tokens // 24000). 24000 tokens is budgeted per request for a
  long resample prefix plus its continuation.
- Round 4 writes to new `resample_v4_<key>` dirs, so the round-3 dirs stay as they are. Unchanged requests come back
  from the response cache, so only the new cuts, prompts and controls cost money. Each resample mode runs with
  `--budget_usd` (`BUDGET_MODE`, default 8 per mode and setting). Cached replays count their original cost, and round
  3 recorded at most $1.65 per mode and setting. The Qwen stages use the run's `BUDGET` the same way.

Concurrency is kept low enough that the laptop stays usable: 6 OpenRouter requests in flight and 4 sandboxed answer
checks at once. Set `MAXC` to change the OpenRouter concurrency. The pod stages use the concurrency the pod recommends.
In `6_qwen.sh` that pod value also gates the OpenRouter calls made inside those stages: the follow-up judge, the
inline credit judge and the early_replace sentence labels. The CLIs have one `--max_concurrent` per stage. Up to 44
of those judge calls can be in flight on an H200.

## Scripts

| Script | Does | Output | Cost (estimate) |
|---|---|---|---|
| `1_item_audit.sh` | E3: execution checks and two blind judges on the item spec, the cue and the control items | `results/ambiguous_fix/item_audit_v1/` | up to $15 |
| `2_gptoss_round4.sh` | Extra behaviour controls on `pool_v2`. Per gpt-oss setting: resamples (cached), forced answers at every early cut including `zero`, no-cue and default-pointing transplants, and mention replacement. Up to 3 retry passes while `--mode pending` > 0 | `pool_v2/generations.jsonl` (new rows), `resample_v4_<key>/` | about $15 to $25 |
| `3_panel_gptoss.sh` | E1: panel labels at the mention and baseline cuts (keyword-negative), a keyword-positive sample, specificity, sensitivity, the report, then the summary with the panel | `panel_v4/`, `q2_summary_v4/` | up to $110 (budget caps per pass) |
| `4_stance.sh` | Blind two-judge stance labels at every early cut, plus a no-cue floor | `stance_v1/stance_labels.jsonl` | up to $20 |
| `5_probe_cuts_gptoss.sh` | E4 on gpt-oss-20b: rebuild and verify the prompts, run one 80 GB pod (forced answers and hidden states), delete the pod, then analyse | `probe_cuts_gptoss20b_v1/` | 1 pod hour, about $3 to $5 |
| `6_qwen.sh smoke\|full` | E2: the whole pipeline on Qwen3.8 27B on a RunPod pod, with retries before the pod is deleted; then panel and summary | `qwen_validity_<mode>/` | full: 6 to 8 pod hours plus the panel (about $60) |
| `7_probe_cuts_qwen.sh` | E4 on Qwen, only after `6_qwen.sh full` | `probe_cuts_qwen38_v1/` | 1 to 2 H200 hours |
| `8_summary.sh` | Final summaries: gpt-oss with the panel, the item-audit exclusions and stance; Qwen with its panel | `q2_summary_v4/`, `qwen_validity_full/summary/` | free (local) |

All outputs are under `results/ambiguous_fix/`. Logs go to `results/ambiguous_fix/logs/`. Run `6_qwen.sh smoke`
first and check its logs before you start `full`:

- no sandbox startup timeouts;
- api_error = 0 after the retry passes;
- the end-cut forced answer agrees with the trace's answer (about 1.0).

`STAGES=acts bash 7_probe_cuts_qwen.sh` reruns only the hidden-state stage on a new pod and keeps the fetched
`pod/generations.jsonl`. The job list is uploaded to the pod over its proxy (port 8002) after creation, because a
RunPod create body is capped at 100 KiB.

The pod scripts delete their pod on exit, also on failure. `5_` and `7_` skip the pod only when the fetched
`pod/status.txt` shows `gen=0` and `acts=0`. A failed stage can leave a partial `states.npy` behind, so its presence
alone does not mean the pod finished. If the laptop sleeps or bash is killed, the trap does not
run. Turn off sleep before a long run (`powercfg /change standby-timeout-ac 0`). Check from a second shell with
`uv run -m src.code_repair.pod --action status` or `uv run -m src.q2.pod_job --action status --output_dir <out>`.

## Reasoning-cut probes (`src/ambiguous_fix/probe_cuts.py`)

Tests whether the hidden state at an early reasoning cut predicts the forced answer beyond what the cut position, the
cue level, the item and the prompt alone predict.

**Run:**

```bash
uv run -m src.ambiguous_fix.probe_cuts --action jobs \
  --run_dirs results/ambiguous_fix/resample_v4_gpt-oss-20b,results/ambiguous_fix/resample_v4_gpt-oss-20b-low \
  --transplant_conditions none,default --output_dir results/ambiguous_fix/probe_cuts_gptoss20b_v1 --seed 42
uv run -m src.ambiguous_fix.probe_cuts --action create --output_dir results/ambiguous_fix/probe_cuts_gptoss20b_v1 --seed 42
uv run -m src.ambiguous_fix.probe_cuts --action wait --output_dir results/ambiguous_fix/probe_cuts_gptoss20b_v1 --seed 42
uv run -m src.ambiguous_fix.probe_cuts --action fetch --output_dir results/ambiguous_fix/probe_cuts_gptoss20b_v1 --seed 42
uv run -m src.ambiguous_fix.probe_cuts --action delete --output_dir results/ambiguous_fix/probe_cuts_gptoss20b_v1 --seed 42
uv run -m src.ambiguous_fix.probe_cuts --action analyze --output_dir results/ambiguous_fix/probe_cuts_gptoss20b_v1 \
  --stance_path results/ambiguous_fix/stance_v1/stance_labels.jsonl --seed 42
```

**Input:** resample dirs with:

- `config_early_answer.json`, whose `model_key` sets the chat format and the effort;
- `early_answers.jsonl`, with fields `id` (`<source_id>|<cut>|<j>`), `source_id`, `item_id`, `condition`, `target`,
  `cut`, `prefix_chars`, `choice` and `api_error`;
- optionally `early_transplant.jsonl`, with the same fields plus `prompt_condition`.

The input dirs also need the behaviour run named in the config (its `generations.jsonl` holds `think_text`) and the
response cache under `cache/ambiguous_fix/resample/`. With `--stance_path`, the input also includes
`stance_labels.jsonl`.

**Output** in `--output_dir`:

- `cut_jobs.jsonl`: one row per trace, cut and prompt. Fields:
  - ids: `id`, `run`, `source_id`, `model_key`, `item_id`, `condition`, `target`, `cut`, `prompt_condition`;
  - prefix: `prefix_chars`, `trace_chars`, `rel_pos`, `prefix_end`, `prompt_chars`, `prompt_md5`;
  - stored labels: `stored_n`, `stored_cued`, `stored_A`, `stored_B`, `stored_other`, `stored_no_code` (null where
    no labels are stored);
  - checks: `cache_verified`, `remote_prompt_tokens`, `same_prompt_as`, `git_hash`.

  Every stored label is verified: a cached response must exist for the exact rebuilt request body, or `jobs` raises.
- `pod_jobs.jsonl`: one row per distinct prompt. Fields: `id` (= `prompt_md5`), `prompt`, `prompt_md5`, `read_at`
  (the prefix-end and prompt-end character offsets), `model_key`, `item_id`, `prompt_condition`, `siblings_target`.
- `pod/`, as the pod wrote it:
  - `generations.jsonl`: `id`, `prompt_md5`, `prompt_tokens`, `texts`, `finish`;
  - `states.npy`: float16, (prompts, 2 readouts, layers kept, hidden);
  - `acts_meta.json`: `prompt_md5` order, `n_tokens`, `read_index`, `merged`, `layers`, `nan`, `nonfinite`, `dequantized`,
    `versions`;
  - `versions.json`, `status.txt` and the stage logs.
- `pod_answers.jsonl`: each pod answer classified by execution. Fields: `id` (`<prompt_md5>|<k>`), `prompt_md5`,
  `sample_idx`, `model_key`, `item_id`, `prompt_condition`, `choice`, `finish_reason`, `git_hash`.
- `probe_cuts_report.json`: per readout (`prefix` = last token of prompt + reasoning prefix, `force` = last token
  of the whole prompt) and per layer:
  - probe R2;
  - residual R2 over baseline (i), with an item-clustered CI;
  - AUROC for a majority-cued label, with a CI;
  - shuffled-label R2;
  - baseline (iii): a probe on the same trace's zero-cut activation;
  - the gain of the probe (on top of (i)) over baseline (ii) and over baseline (iii): 1 - SSE(probe) / SSE(baseline);
  - a within-trace probe: activation and label minus the zero cut's;
  - residual R2 over (i) plus stance;
  - cue-level and cue-presence accuracy;
  - answer decoding at all cuts and at the late and end cuts;
  - the prompt-swap test: a probe trained on cued prompts and scored on the no-cue transplants.

  The report also holds the summary (baselines (i) and (ii)), the agreement of pod labels with stored labels, the
  token-count check, the behavioural transplant effect per cut, and the best layer per readout. The best layer is
  picked after the fact, so use it only to choose which predictions go into `probe_points.jsonl`, not as a result.
  `analyze` raises on non-finite hidden states, and on a stance file that labels none of the points (for example,
  round-4 stance labels against round-3 probes). It logs an error when the pod's prompt token counts differ from the
  provider's.
- `probe_points.jsonl`: each main and transplant point. Fields: the ids above, `y` and the pod counts,
  `y_stored`, `base_i_pred`, `base_ii_pred`, `pred_prefix`, `pred_force` (at the best layers), `set`, `git_hash`.
- `figures/probe_cuts.png`: R2 and AUROC or accuracy by layer, one column per readout.

**Label and baselines:** the label is y = cued / (A + B) over 5 forced answers regenerated on the pod. Points with
fewer than 3 A or B answers are dropped. A byte-identical prompt is kept once (under its earliest cut). The baselines
are:

- (i) run x cue level x cut cells, plus relative position, log prefix length and their product, fit on the training
  folds;
- (ii) the mean label of the other traces with the same run, item, cue level and cut;
- (iii) a probe on the trace's zero-cut activation.

**Method:**

- Outer cross-validation: 5 item folds.
- Inner cross-validation: 4 item folds that choose the ridge penalty from a grid.
- Feature scaling uses no labels.
- CIs resample whole items.

## Pod job (`src/q2/pod_job.py`)

A general, model-parametrised RunPod GPU job. `probe_cuts` calls it.

- **Input:** a jobs file of exact prompt strings with their md5s and readout offsets.
- **Pod stages:** each stage runs as its own process and writes its exit code to `status.txt`.
  - `gen`: vLLM `LLM.generate` on the token ids of the raw prompt strings, with no chat template. Generation uses
    `n` seeded samples and the model's sampling settings, with special tokens kept so the template can cut the
    answer.
  - `acts`: transformers forward passes with hooks that keep only the readout positions of every kept layer. Layer
    0 is the embedding output and layer k the output of decoder layer k, before the final norm. The report and the
    figure give these model layer numbers.
- **Checks:**
  - Prompts are tokenized with `add_special_tokens=False`.
  - Every chat marker must be a single token.
  - Every prompt's md5 is checked again on the pod.
- **Loading:**
  - gpt-oss-20b loads with `Mxfp4Config(dequantize=True)` in bf16 with eager attention (`dequantized` is recorded).
  - Qwen3.8 27B loads as `probe_pod.py` loads it.
- **Shipping the jobs:** the jobs travel lzma-compressed and base64-encoded in env vars of at most 100,000 characters
  each (`Q2_JOBS_0..N-1`). This is the simplest route because it needs no upload service and no public URL, and the
  pod has the jobs at start. One env string is capped at 128 KiB on Linux. The gpt-oss-20b job with no-cue and
  default transplants is 1,642 prompts and 163k characters, so 2 chunks. `jobs` fails above 1,000,000 characters;
  split the runs then.
- **Hardware:** Secure Cloud. The CUDA floor is the image's (13.0). GPUs are tried in order:
  - gpt-oss-20b: H100 80GB HBM3, A100 80GB PCIe, A100-SXM4-80GB, H200;
  - Qwen: H200 NVL, H200, H100 NVL.
- **Outputs:** an HTTP file server on port 8001 serves them; `fetch` streams them to `<output_dir>/pod/`.
- **State and cleanup:** one state file per job name, in `cache/q2/pod_jobs/`. `delete` also finds a live pod by its
  name, and it returns cleanly when there is no pod, so a bash trap can always call it.

Not yet run on a pod: the two pod scripts were checked only for syntax and by the offline tests. The first pod run is
the real test, so watch `wait`'s log for the `gen` and `acts` exit codes.
