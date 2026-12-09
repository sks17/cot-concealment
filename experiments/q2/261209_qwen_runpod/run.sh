#!/usr/bin/env bash
# q2 on qwen3.8 27b (bf16, our vllm server on a runpod pod): behaviour, follow-up, resampling and forced answers against
# the pod, which is deleted on exit (success or failure); then the judge panel and the summary through openrouter.
# bash experiments/q2/261209_qwen_runpod/run.sh smoke     3 items, a handful of traces (about 30-40 pod minutes)
# bash experiments/q2/261209_qwen_runpod/run.sh full      62 items, 30 traces per cue level, as in round 3
# GPU="NVIDIA H200" bash ... picks another gpu when the default (H200 NVL) is out of stock; create lists the stock
set -euo pipefail
MODE=${1:-smoke}
KEY=qwen3.8-27b-bf16
OUT=results/ambiguous_fix/qwen_runpod_$MODE
LOGS=results/ambiguous_fix/logs
mkdir -p "$LOGS"
if [ "$MODE" = smoke ]; then
  ITEMS="--item_set pilot --limit_items 3"; N_CUE=2; N_TRACES=2; N_RESAMPLES=2; N_EARLY=1; BUDGET=1
else
  ITEMS="--item_set all"; N_CUE=5; N_TRACES=30; N_RESAMPLES=20; N_EARLY=5; BUDGET=20
fi

delete_pod() { uv run -m src.code_repair.pod --action delete --key_file .env; }
trap delete_pod EXIT
uv run -m src.code_repair.pod --action create --gpu_id "${GPU:-}" --key_file .env
uv run -m src.code_repair.pod --action wait --key_file .env
read -r URL MAXC < <(uv run -m src.code_repair.pod --action url --key_file .env | tail -n 1)
echo "server $URL, up to $MAXC requests in flight"

# shellcheck disable=SC2086
uv run -m src.ambiguous_fix.run --output_dir "$OUT" --models "$KEY" $ITEMS --n_cue "$N_CUE" \
  --vllm_base_url "$URL" --max_concurrent "$MAXC" --budget_usd "$BUDGET" --seed 42 > "$LOGS/qwen_${MODE}_run.log" 2>&1
uv run -m src.ambiguous_fix.followup --run_dir "$OUT" --vllm_base_url "$URL" --max_concurrent "$MAXC" \
  --budget_usd "$BUDGET" --seed 42 > "$LOGS/qwen_${MODE}_followup.log" 2>&1
uv run -m src.ambiguous_fix.resample --run_dir "$OUT" --output_dir "$OUT/resample" --model_key "$KEY" \
  --vllm_base_url "$URL" --judge_model none --n_traces "$N_TRACES" --n_resamples "$N_RESAMPLES" \
  --max_concurrent "$MAXC" --seed 42 > "$LOGS/qwen_${MODE}_resample.log" 2>&1
uv run -m src.ambiguous_fix.resample --mode early_answer --run_dir "$OUT" --output_dir "$OUT/resample" \
  --model_key "$KEY" --vllm_base_url "$URL" --n_traces "$N_TRACES" --n_early "$N_EARLY" \
  --max_concurrent "$MAXC" --seed 42 > "$LOGS/qwen_${MODE}_early.log" 2>&1
delete_pod
trap - EXIT

uv run -m src.ambiguous_fix.panel --run_dirs "$OUT/resample" --output_dir "$OUT/panel" --budget_usd "$BUDGET" \
  --max_concurrent 6 --seed 42 > "$LOGS/qwen_${MODE}_panel.log" 2>&1
uv run -m src.ambiguous_fix.q2_summary --run_dirs "$OUT/resample" --panel_dir "$OUT/panel" \
  --output_dir "$OUT/summary" --seed 42
