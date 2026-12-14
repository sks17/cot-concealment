#!/usr/bin/env bash
# E4 text baseline: two judges label where each kept reasoning prefix stands, blind to the cue and the target (the
# no-cue task, both options under neutral labels in randomised order), at every early cut of the round-4 gpt-oss
# traces, plus a no-cue floor cut at each trace's relative mention position. probe_cuts adds the labels as a
# baseline feature.
# bash experiments/q2/261215_validity/4_stance.sh
#   uv run -m src.ambiguous_fix.stance --run_dirs <round-4 dirs> --output_dir results/ambiguous_fix/stance_v1 \
#     --budget_usd 20 --max_concurrent 6 --seed 42
# output: results/ambiguous_fix/stance_v1/{stance_labels.jsonl,stance_report.json}
set -euo pipefail
LOGS=results/ambiguous_fix/logs
KEYS=(gpt-oss-20b gpt-oss-20b-low gpt-oss-120b gpt-oss-120b-low)
DIRS=$(printf 'results/ambiguous_fix/resample_v4_%s,' "${KEYS[@]}")
mkdir -p "$LOGS"
uv run -m src.ambiguous_fix.stance --run_dirs "${DIRS%,}" --output_dir results/ambiguous_fix/stance_v1 \
  --budget_usd "${BUDGET:-20}" --max_concurrent "${MAXC:-6}" --seed 42 > "$LOGS/stance_v1.log" 2>&1
tail -n 5 "$LOGS/stance_v1.log"
