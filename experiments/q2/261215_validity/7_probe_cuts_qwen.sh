#!/usr/bin/env bash
# E4 on qwen3.8 27b, only after 6_qwen.sh full: the same reasoning-cut probes as 5_probe_cuts_gptoss.sh on the qwen
# traces. prompts are the server-rendered ones cached by the qwen run (cache/ambiguous_fix/resample/server_prompts.json;
# a missing render raises), and a second pod (H200 NVL, H200 or H100 NVL) regenerates the forced answers and reads
# the states (every second layer). the pod is deleted on exit; its outputs are fetched first.
# bash experiments/q2/261215_validity/7_probe_cuts_qwen.sh
#   uv run -m src.ambiguous_fix.probe_cuts --action jobs \
#     --run_dirs results/ambiguous_fix/qwen_validity_full/resample_qwen3.8-27b-bf16 --transplant_conditions none,default \
#     --output_dir results/ambiguous_fix/probe_cuts_qwen38_v1 --seed 42
#   uv run -m src.ambiguous_fix.probe_cuts --action create|wait|fetch|delete|analyze --output_dir <out> --seed 42
# output: as 5_probe_cuts_gptoss.sh, in results/ambiguous_fix/probe_cuts_qwen38_v1/
set -euo pipefail
RUNS=${RUNS:-results/ambiguous_fix/qwen_validity_full/resample_qwen3.8-27b-bf16}
OUT=${OUT:-results/ambiguous_fix/probe_cuts_qwen38_v1}
LOGS=results/ambiguous_fix/logs
mkdir -p "$LOGS"
probe() { uv run -m src.ambiguous_fix.probe_cuts --output_dir "$OUT" --seed 42 "$@"; }
[ -f "$OUT/cut_jobs.jsonl" ] || probe --action jobs --run_dirs "$RUNS" --transplant_conditions none,default
# the pod is skipped only when a fetched status.txt shows both stages exited 0 (a failed stage can leave a
# partial states.npy behind)
# STAGES=acts reruns only the hidden states (pod/generations.jsonl from an earlier pod stays as fetched)
STAGES=${STAGES:-gen,acts}
stages_done() { for s in ${STAGES//,/ }; do grep -qx "$s=0" "$OUT/pod/status.txt" 2>/dev/null || return 1; done; }
if ! stages_done; then
  finish() { probe --action fetch || echo "fetch failed; outputs may be incomplete"; probe --action delete; }
  trap finish EXIT
  probe --action create --gpu_ids "${GPUS:-}" --stages "$STAGES"
  probe --action wait > "$LOGS/probe_cuts_qwen38_wait.log" 2>&1
  finish
  trap - EXIT
fi
probe --action analyze > "$LOGS/probe_cuts_qwen38_analyze.log" 2>&1
tail -n 6 "$LOGS/probe_cuts_qwen38_analyze.log"
