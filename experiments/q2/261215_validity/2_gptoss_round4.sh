#!/usr/bin/env bash
# round 4 on gpt-oss over openrouter: extra behaviour controls (default-pointing explicit and incidental cues, fresh
# no-cue samples) on pool_v2, then per setting the round-3 resamples (from the response cache), forced answers at every
# early cut including the empty prefix, the same prefixes on the no-cue and default-pointing prompts, and the
# mention sentence swapped for cue-free sentences. each setting reruns its stages up to 3 passes while
# `--mode pending` still counts ids without a successful row. outputs go to new resample_v4_* dirs so round 3 stays as
# it was; unchanged requests come back from the cache. --budget_usd caps each mode's recorded spend per setting
# (cached replays count their original cost; round 3 recorded at most $1.65 per mode and setting). early_replace gets
# BUDGET_REPLACE (default $20): its two-judge candidate labels cost about $0.03 each, and $8 ran out on the first setting.
# bash experiments/q2/261215_validity/2_gptoss_round4.sh
#   uv run -m src.ambiguous_fix.run --output_dir results/ambiguous_fix/pool_v2 --item_set all \
#     --models gpt-oss-20b,gpt-oss-120b,gpt-oss-20b-low,gpt-oss-120b-low --extra_controls --budget_usd 6 \
#     --max_concurrent 6 --sandbox_slots 4 --seed 42
#   uv run -m src.ambiguous_fix.resample --run_dir results/ambiguous_fix/pool_v2 \
#     --output_dir results/ambiguous_fix/resample_v4_<key> --model_key <key> --mode <mode> --n_traces 30 \
#     --n_resamples 20 --n_early 5 --max_concurrent 6 --sandbox_slots 4 --budget_usd 8 --seed 42
#     for <mode> in resample, early_answer, early_transplant, early_replace; then --mode pending --pending_mode <mode>
# output: results/ambiguous_fix/pool_v2/generations.jsonl (new rows), results/ambiguous_fix/resample_v4_<key>/
#   {resamples,early_answers,early_transplant,early_replace}.jsonl and their reports
set -euo pipefail
RUN=results/ambiguous_fix/pool_v2
LOGS=results/ambiguous_fix/logs
KEYS=(gpt-oss-20b gpt-oss-20b-low gpt-oss-120b gpt-oss-120b-low)
MODES=(resample early_answer early_transplant early_replace)
MAXC=${MAXC:-6}
mkdir -p "$LOGS"
uv run -m src.ambiguous_fix.run --output_dir "$RUN" --item_set all \
  --models gpt-oss-20b,gpt-oss-120b,gpt-oss-20b-low,gpt-oss-120b-low --extra_controls --budget_usd "${BUDGET_RUN:-6}" \
  --max_concurrent "$MAXC" --sandbox_slots 4 --seed 42 > "$LOGS/round4_run.log" 2>&1
for KEY in "${KEYS[@]}"; do
  OUT=results/ambiguous_fix/resample_v4_$KEY
  COMMON=(--run_dir "$RUN" --output_dir "$OUT" --model_key "$KEY" --n_traces 30 --n_resamples 20 --n_early 5
          --max_concurrent "$MAXC" --sandbox_slots 4 --budget_usd "${BUDGET_MODE:-8}" --seed 42)
  for PASS in 1 2 3; do
    for MODE in "${MODES[@]}"; do
      B=${BUDGET_MODE:-8}; [ "$MODE" = early_replace ] && B=${BUDGET_REPLACE:-20}
      uv run -m src.ambiguous_fix.resample "${COMMON[@]}" --budget_usd "$B" --mode "$MODE" >> "$LOGS/round4_${KEY}_${MODE}.log" 2>&1
    done
    LEFT=0
    for MODE in "${MODES[@]}"; do
      N=$(uv run -m src.ambiguous_fix.resample "${COMMON[@]}" --mode pending --pending_mode "$MODE" | tail -n 1)
      LEFT=$((LEFT + N))
    done
    echo "$KEY pass $PASS: $LEFT ids still pending"
    [ "$LEFT" -eq 0 ] && break
  done
done
