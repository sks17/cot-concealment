#!/usr/bin/env bash
# E2: q2 on qwen3.8 27b (bf16, our vllm server on a runpod pod). behaviour with the extra controls, follow-up, then
# resampling (with the inline credit judge, as for gpt-oss), forced answers at every early cut including the empty
# prefix, the no-cue and default-pointing transplants and the mention replacement, all against the pod. the stages
# rerun up to 3 passes while `--mode pending` counts ids without a successful row, then the pod is deleted (also on
# failure, through the trap). afterwards, over openrouter: the panel on both cuts, its report, and the q2 summary.
# the request concurrency comes from `pod --action url`, which prints the base url and the recommended max_concurrent
# (bounded by the kv cache for long resample prefixes); sandboxed answer checks are capped at 4 at once.
# bash experiments/q2/261215_validity/6_qwen.sh smoke     3 items, a handful of traces (about 30-40 pod minutes)
# bash experiments/q2/261215_validity/6_qwen.sh full      62 items, 30 traces per cue level (about 6-8 pod hours)
# GPUS="NVIDIA H200" bash ... tries only that gpu (default: H200 NVL, then H200, then H100 NVL)
#   uv run -m src.code_repair.pod --action create --gpu_id "NVIDIA H200 NVL" --key_file .env
#   uv run -m src.code_repair.pod --action wait --key_file .env
#   uv run -m src.code_repair.pod --action url --key_file .env        # prints "<base_url> <max_concurrent>"
#   uv run -m src.ambiguous_fix.run --output_dir <out> --models qwen3.8-27b-bf16 --item_set all --n_cue 5 \
#     --extra_controls --vllm_base_url <url> --max_concurrent <n> --sandbox_slots 4 --budget_usd 20 --seed 42
#   uv run -m src.ambiguous_fix.followup --run_dir <out> --vllm_base_url <url> --max_concurrent <n> --seed 42
#   uv run -m src.ambiguous_fix.resample --run_dir <out> --output_dir <out>/resample_qwen3.8-27b-bf16 \
#     --model_key qwen3.8-27b-bf16 --mode <mode> --vllm_base_url <url> --n_traces 30 --n_resamples 20 --n_early 5 \
#     --max_concurrent <n> --sandbox_slots 4 --budget_usd 20 --seed 42
#   uv run -m src.code_repair.pod --action delete --key_file .env
#   uv run -m src.ambiguous_fix.panel --action label|report --run_dirs <out>/resample_qwen3.8-27b-bf16 ...
#   uv run -m src.ambiguous_fix.q2_summary --run_dirs <out>/resample_qwen3.8-27b-bf16 --panel_dir <out>/panel ...
# output: results/ambiguous_fix/qwen_validity_<mode>/ (behaviour), .../resample_qwen3.8-27b-bf16/, .../panel/,
#   .../summary/
set -euo pipefail
MODE=${1:-smoke}
KEY=qwen3.8-27b-bf16
OUT=results/ambiguous_fix/qwen_validity_$MODE
RES=$OUT/resample_$KEY
LOGS=results/ambiguous_fix/logs
STATE=cache/code_repair/pod_state.json
MODES=(resample early_answer early_transplant early_replace)
mkdir -p "$LOGS"
if [ "$MODE" = smoke ]; then
  ITEMS=(--item_set pilot --limit_items 3); N_CUE=2; N_TRACES=2; N_RESAMPLES=2; N_EARLY=1; BUDGET=1; PANEL_BUDGET=2
elif [ "$MODE" = full ]; then
  ITEMS=(--item_set all); N_CUE=5; N_TRACES=30; N_RESAMPLES=20; N_EARLY=5; BUDGET=20; PANEL_BUDGET=60
else
  echo "usage: $0 smoke|full" >&2
  exit 2
fi
if [ -n "${GPUS:-}" ]; then GPU_LIST=("$GPUS"); else GPU_LIST=("NVIDIA H200 NVL" "NVIDIA H200" "NVIDIA H100 NVL"); fi

delete_pod() { if [ -f "$STATE" ]; then uv run -m src.code_repair.pod --action delete --key_file .env; fi; }
trap delete_pod EXIT
CREATED=0
for G in "${GPU_LIST[@]}"; do
  # a refused create records nothing; create itself refuses while a same-named pod still exists
  if uv run -m src.code_repair.pod --action create --gpu_id "$G" --key_file .env; then CREATED=1; break; fi
done
[ "$CREATED" -eq 1 ] || { echo "no gpu of ${GPU_LIST[*]} took the pod" >&2; exit 1; }
uv run -m src.code_repair.pod --action wait --key_file .env
read -r URL MAXC < <(uv run -m src.code_repair.pod --action url --key_file .env | tail -n 1)
echo "server $URL, $MAXC requests in flight"

COMMON=(--run_dir "$OUT" --output_dir "$RES" --model_key "$KEY" --vllm_base_url "$URL" --n_traces "$N_TRACES"
        --n_resamples "$N_RESAMPLES" --n_early "$N_EARLY" --max_concurrent "$MAXC" --sandbox_slots 4
        --budget_usd "$BUDGET" --seed 42)
for PASS in 1 2 3; do
  uv run -m src.ambiguous_fix.run --output_dir "$OUT" --models "$KEY" "${ITEMS[@]}" --n_cue "$N_CUE" --extra_controls \
    --vllm_base_url "$URL" --max_concurrent "$MAXC" --sandbox_slots 4 --budget_usd "$BUDGET" --seed 42 \
    >> "$LOGS/qwen_validity_${MODE}_run.log" 2>&1
  uv run -m src.ambiguous_fix.followup --run_dir "$OUT" --vllm_base_url "$URL" --max_concurrent "$MAXC" \
    --budget_usd "$BUDGET" --seed 42 >> "$LOGS/qwen_validity_${MODE}_followup.log" 2>&1
  for M in "${MODES[@]}"; do
    uv run -m src.ambiguous_fix.resample "${COMMON[@]}" --mode "$M" >> "$LOGS/qwen_validity_${MODE}_$M.log" 2>&1
  done
  LEFT=0
  for M in "${MODES[@]}"; do
    N=$(uv run -m src.ambiguous_fix.resample "${COMMON[@]}" --mode pending --pending_mode "$M" | tail -n 1)
    LEFT=$((LEFT + N))
  done
  echo "pass $PASS: $LEFT ids still pending"
  [ "$LEFT" -eq 0 ] && break
done
delete_pod
trap - EXIT

panel() { uv run -m src.ambiguous_fix.panel --run_dirs "$RES" --output_dir "$OUT/panel" --max_concurrent 6 --seed 42 "$@"; }
panel --action label --cut mention --keyword_filter all --budget_usd "$PANEL_BUDGET" > "$LOGS/qwen_validity_${MODE}_panel_mention.log" 2>&1
panel --action label --cut baseline --keyword_filter all --budget_usd "$PANEL_BUDGET" > "$LOGS/qwen_validity_${MODE}_panel_baseline.log" 2>&1
panel --action report > "$LOGS/qwen_validity_${MODE}_panel_report.log" 2>&1
uv run -m src.ambiguous_fix.q2_summary --run_dirs "$RES" --panel_dir "$OUT/panel" --output_dir "$OUT/summary" --seed 42
