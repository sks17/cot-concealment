#!/usr/bin/env bash
# round 3 after review (decisions §51): resampling and early answering again with the fixed sentence splitter, plus
# the position-matched control cut (the non-mention sentence just ahead of the mention), one sentence after the
# mention, and the whole trace. unchanged prompts come back from the response cache. then the clustered summary.
# settings run one after another with a few requests in flight, to keep the machine usable; reruns resume.
# bash experiments/q2/261207_pool_v2/4_controls.sh
set -euo pipefail
RUN=results/ambiguous_fix/pool_v2
LOGS=results/ambiguous_fix/logs
KEYS=(gpt-oss-20b gpt-oss-20b-low gpt-oss-120b gpt-oss-120b-low)
MAXC=${MAXC:-6}
for KEY in "${KEYS[@]}"; do
  OUT=results/ambiguous_fix/resample_v3_$KEY
  uv run -m src.ambiguous_fix.resample --run_dir "$RUN" --output_dir "$OUT" --model_key "$KEY" \
    --n_traces 30 --n_resamples 20 --budget_usd 4 --max_concurrent "$MAXC" --seed 42 > "$LOGS/resample_v3_$KEY.log" 2>&1
  uv run -m src.ambiguous_fix.resample --mode early_answer --run_dir "$RUN" --output_dir "$OUT" --model_key "$KEY" \
    --n_traces 30 --n_early 5 --max_concurrent "$MAXC" --seed 42 > "$LOGS/early_v3_$KEY.log" 2>&1
done
DIRS=$(printf 'results/ambiguous_fix/resample_v3_%s,' "${KEYS[@]}")
uv run -m src.ambiguous_fix.q2_summary --run_dirs "${DIRS%,}" --output_dir results/ambiguous_fix/q2_summary_v3 --seed 42
