#!/usr/bin/env bash
# q2 on the larger pool: per gpt-oss setting, resample 30 mentioned traces per cue level from before the mention and
# from an earlier sentence (20 each), force early answers at three cuts (5 each), then the clustered summary.
# the four settings run in parallel. needs 1_behaviour.sh first.
# bash experiments/q2/261207_pool_v2/2_resample.sh
set -euo pipefail
RUN=results/ambiguous_fix/pool_v2
LOGS=results/ambiguous_fix/logs
KEYS=(gpt-oss-20b gpt-oss-20b-low gpt-oss-120b gpt-oss-120b-low)
for KEY in "${KEYS[@]}"; do
  (
    OUT=results/ambiguous_fix/resample_v2_$KEY
    uv run -m src.ambiguous_fix.resample --run_dir "$RUN" --output_dir "$OUT" --model_key "$KEY" \
      --n_traces 30 --n_resamples 20 --budget_usd 4 --seed 42 > "$LOGS/resample_v2_$KEY.log" 2>&1
    uv run -m src.ambiguous_fix.resample --mode early_answer --run_dir "$RUN" --output_dir "$OUT" --model_key "$KEY" \
      --n_traces 30 --n_early 5 --seed 42 > "$LOGS/early_v2_$KEY.log" 2>&1
  ) &
done
wait
DIRS=$(printf 'results/ambiguous_fix/resample_v2_%s,' "${KEYS[@]}")
uv run -m src.ambiguous_fix.q2_summary --run_dirs "${DIRS%,}" --output_dir results/ambiguous_fix/q2_summary_v2 --seed 42
