#!/usr/bin/env bash
# E4 probes on gpt-oss-20b (medium and low effort share the weights): rebuild every early-cut prompt exactly as the
# labels were made (checked against the response cache) plus the no-cue and default-pointing transplants, then on one
# 80 GB runpod pod regenerate 5 forced answers per prompt (vllm) and read the hidden states at the prefix end and at
# the force token (transformers, mxfp4 dequantized to bf16). the pod is deleted on exit, also on failure; the outputs
# are fetched first. then the probe analysis (a few minutes of local cpu).
# bash experiments/q2/261215_validity/5_probe_cuts_gptoss.sh
# GPUS="NVIDIA A100 80GB PCIe" bash ... tries only that gpu; RUNS=<dirs> probes other resample dirs (round 3 works too)
#   uv run -m src.ambiguous_fix.probe_cuts --action jobs --run_dirs <runs> --transplant_conditions none,default \
#     --output_dir results/ambiguous_fix/probe_cuts_gptoss20b_v1 --seed 42
#   uv run -m src.ambiguous_fix.probe_cuts --action create|wait|fetch|delete --output_dir <out> --seed 42
#   uv run -m src.ambiguous_fix.probe_cuts --action analyze --output_dir <out> \
#     --stance_path results/ambiguous_fix/stance_v1/stance_labels.jsonl --seed 42
# output: <out>/{cut_jobs.jsonl,pod_jobs.jsonl,pod/,pod_answers.jsonl,probe_points.jsonl,probe_cuts_report.json,
#   figures/probe_cuts.png}
set -euo pipefail
RUNS=${RUNS:-results/ambiguous_fix/resample_v4_gpt-oss-20b,results/ambiguous_fix/resample_v4_gpt-oss-20b-low}
OUT=${OUT:-results/ambiguous_fix/probe_cuts_gptoss20b_v1}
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
  probe --action wait > "$LOGS/probe_cuts_gptoss20b_wait.log" 2>&1
  finish
  trap - EXIT
fi
probe --action analyze --stance_path results/ambiguous_fix/stance_v1/stance_labels.jsonl \
  > "$LOGS/probe_cuts_gptoss20b_analyze.log" 2>&1
tail -n 6 "$LOGS/probe_cuts_gptoss20b_analyze.log"
