# 06. Infrastructure: APIs, caches, sandbox, GPUs, keys and data files

Audience: an AI agent that has to run or rerun anything in the code-cue pipelines.

## 1. Keys and environment

- `.env` (gitignored) holds keys. `.env.example` lists every name.
- Code-cue modules (`src/code_repair`, `src/impossible_lcb`, `src/ambiguous_fix`, `eval.py`) read named lines from
  the file passed as `--key_file` (default `.env`) via `src.code_repair.keys.read_key`: `OPENROUTERAPI` or, when that
  line is absent, `OPENROUTER_API_KEY` (all
  OpenRouter calls), `RUNPODAPI` (pod launchers), `VLLMAPI` (a self-hosted vLLM server's key).
- The multiple-choice pipeline on `main` reads environment variables: `OPENROUTER_API_KEY`, `OPENROUTER_BASE_URL`,
  `JUDGE_MODEL`, `HF_TOKEN`.
- Never print, log or commit key values.

## 2. OpenRouter

- Client: `src.code_repair.generate.make_client` (OpenAI SDK pointed at OpenRouter, SDK retries off, 1,800 s
  timeout). All retries go through `call_cached` (up to 6 retries, exponential backoff capped at 60 s, honours
  `Retry-After`).
- Providers are pinned with no fallback (`provider.order = [one provider]`, `allow_fallbacks = false`, and for chat
  requests `require_parameters = true`), so a run never silently switches hardware or quantization. Pins live in
  `src/code_repair/config.py` (`MODELS`): gpt-oss-20b `parasail/fp4`, gpt-oss-120b `deepinfra/bf16`, Qwen3.8 27B
  `deepinfra/fp8`, Qwen3.8 Max `alibaba`.
- Chat requests (`request_body`) are used for first-pass generation. Raw `/completions` requests are used by
  `resample.py` and `probe_colab.py` so a hand-rendered prompt and reasoning prefix can be sent.
- Every row records `cost_usd` from OpenRouter's `usage.cost`.

## 3. Response caches (`cache/`, gitignored)

- `call_cached` stores each successful response at `cache/<area>/<request hash>.json` before returning it; errors
  and incomplete streams are never cached. Areas: `cache/code_repair/gen` (first-pass generations), the judge cache
  in `src/code_repair/judge.py`, `cache/ambiguous_fix/resample`, `cache/ambiguous_fix/judge2`,
  `cache/ambiguous_fix/probe_colab`, and others per module.
- The hash covers the whole request body (model, provider, messages or prompt, sampling, seed). Identical requests
  are free and deterministic; any change makes a new paid request.
- `--offline` makes a cache miss raise instead of calling the API (reproduction checks).
- Recorded `cost_usd` on rows replayed from the cache is the original cost, so per-run spend summed from rows
  overstates new spend on reruns.

## 4. Budgets and concurrency

- `--budget_usd`: no new request starts once the run's recorded spend reaches it (`run.py`, `followup.py`'s
  follow-up question, `resample.py` resample mode, `judge2.py`, `generate_items.py`, `probe_colab.py gen`).
  `followup.py`'s judge step does not check it; `eval.py` and
  `provider_check.py` have no budget flag.
- `--max_concurrent`: requests in flight (default 16; 8 in `generate_items.py`). On the project laptop, 16 plus sandbox subprocesses made the
  machine unusable; round 3 ran at 3.

## 5. The code sandbox (`src/code_repair/sandbox.py`)

- Model-written code runs in a child Python process (`_sandbox_child.py`, `_script_child.py`) with time and memory
  limits (2 GiB memory cap, enforced through a job object on Windows; the whole process tree is killed on timeout).
- A child must start within `STARTUP_TIMEOUT_S = 30` seconds or the call raises. Under heavy load (or at below-normal
  process priority) this can trip; rerun with fewer concurrent requests. Runs resume from their JSONL outputs.

## 6. GPUs

- **Colab** (used for gpt-oss-20b activations): an L4 is enough. `pip install kernels==0.18.2` keeps the MXFP4
  weights packed (about 14 GB); newer `kernels` releases fall outside what Colab's transformers accepts, and without
  a usable version transformers unpacks to bf16 (about 42 GB) and fails. The notebook flow as coded:
  `probe_colab --action jobs` writes `jobs.json` and its gzip+base64 form `jobs.b64`; in Colab, `pip install
  kernels==0.18.2`, set a `JOBS` variable to the text of `jobs.b64`, run `COLAB_SCRIPT`, which saves `acts.npz` in
  the working directory; download it into the output dir; `--action analyze`. For the 558-prompt run the base64
  text was too long to paste, so `jobs.json` was uploaded to `/content` and the cell was edited to read it (the
  edited cell is not in the repository). A T4 cannot run it.
- **RunPod** (used for Qwen3.8 27B bf16 generation and activations): `src/code_repair/pod.py` (vLLM server pod for
  `eval.py`) and `src/ambiguous_fix/probe_pod.py` (one-shot probe job). Pods are created through the RunPod REST
  API with `RUNPODAPI`. The job scripts `probe_pod.py` uploads end with `os._exit(0)` because a vLLM shutdown hang
  once kept a pod billing.
  Always confirm pods are deleted after a run. The team has a shared RunPod account; put its key in `RUNPODAPI`.
- **Local** (Qwen3-0.6B thin pilot only): `probe_pilot.py`.

## 7. What is in git and what is not

- Committed: code, tests, docs, item data, small results, summaries, reports and figures.
- Not committed (`.gitignore`): `.env`, `cache/`, `*.npz` activations, run logs (`results/*/logs/`), and every
  code-cue file over 5 MB (the pre-commit hook `check-added-large-files --maxkb=5000` blocks new ones; older
  multiple-choice results on `main` above that size are tracked). The exact list is at the end of `.gitignore`,
  including `data/processed/code_repair/tests.jsonl`, which `eval.py` needs (rebuild it with the pool stage).
- The Q2 files over 5 MB are committed gzipped beside their original path. Unpack before running the summary or
  judge scripts on them:

```bash
find results/ambiguous_fix -name '*.jsonl.gz' ! -name '*.part0*' -exec gunzip -kf {} \;
# two qwen files are split in halves to stay under the 5 MB hook
for f in results/ambiguous_fix/qwen_validity_full/generations.jsonl \
         results/ambiguous_fix/qwen_validity_full/resample_qwen3.8-27b-bf16/resamples.jsonl; do
  gunzip -c "$f".part00.jsonl.gz "$f".part01.jsonl.gz > "$f"; done
```

  Gzipped: `pool_v2/generations.jsonl`, `resample_v2_gpt-oss-{20b,120b}/resamples.jsonl`,
  `resample_v3_gpt-oss-{20b,120b}/resamples.jsonl`, `probe_gptoss20b_v2/generations.jsonl`; round 4: `resample_v4_gpt-oss-{20b,120b}/resamples.jsonl`,
  `resample_v4_gpt-oss-{20b,20b-low,120b,120b-low}/early_transplant.jsonl`, `panel_v4/panel_plan.jsonl`, and in
  `qwen_validity_full/` `labels_todo.jsonl`, `panel/panel_labels.jsonl`, `resample_qwen3.8-27b-bf16/early_transplant.jsonl`
  plus the two split files above. Hidden states of the reasoning-cut probes (`probe_cuts_*/pod/states.npy`,
  0.5 and 0.8 GB) stay local.
- Not available at all from git: activations (`acts.npz`, 6–69 MB each), `probe_qwen38/pod/generations.json`, the
  large code-repair generation files and ImpossibleBench trajectories. Regenerating them costs API or GPU money; the response cache that would make it
  free is local to the original machine.

## 8. Tests

- `uv run -m pytest tests/ -q -p no:cacheprovider` runs everything. Tests that call the API skip when there is no
  `.env` file (a `.env` without `OPENROUTERAPI` makes them fail instead); tests that need cached smoke runs or
  downloaded source data skip when those files are absent; three sandbox tests are Windows-only. The sandbox tests
  start subprocesses and take a few minutes.
- Test files: `tests/test_af_*.py` (ambiguous_fix / Q2), `tests/test_cr_*.py` (code repair, sandbox, client),
  `tests/test_ib_agent.py` (ImpossibleBench), the rest for the multiple-choice pipeline.

## 9. Running a model on our vLLM pod (any stage with `--vllm_base_url`)

1. `uv run -m src.code_repair.pod --action create [--gpu_id "NVIDIA H200"]`: creates a Secure Cloud pod serving
   `Qwen/Qwen3.8-27B` at a pinned revision in bf16 (`VLLM_SERVE` in `src/code_repair/config.py`). The default GPU
   (H200 NVL) is often out of stock; a failed create lists the stock and prices of GPUs that fit and creates nothing.
   Supported GPUs and their concurrency caps: H200 NVL 48, H200 48, H100 NVL 24.
2. `--action wait`: polls until the server lists the model and refuses requests without `VLLMAPI`; prints the KV
   cache size. In the December 2026 smoke runs the server was ready after 32 minutes once and 3 minutes once (the weight
   download dominates and varies by host).
3. `--action url`: prints the `/v1` url and the concurrency cap, for scripts.
4. Run stages with `--vllm_base_url <url> --max_concurrent <cap>`. Chat requests and raw completions are streamed
   (the RunPod proxy cuts a response that sends nothing for 100 s). Resume prompts come from the server's own chat
   template via `/tokenize` and `/detokenize` (`src.q2.templates.ServerPrompts`), cached in
   `cache/ambiguous_fix/resample/server_prompts.json`.
5. `--action delete`, then `--action status` to confirm 0 pods. `experiments/q2/261209_qwen_runpod/run.sh` does all
   of this and deletes the pod on exit, also when a stage fails.

Costs seen: H200 $5.29/h (Secure Cloud), so a smoke run costs about $3–4, most of it start-up. The served model id
carries the revision (`Qwen/Qwen3.8-27B@37561816`), so cached responses survive a new pod.
