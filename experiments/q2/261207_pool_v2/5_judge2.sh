#!/usr/bin/env bash
# second judge on the round 3 continuations (decisions §51): claude-haiku-5.5 relabels every continuation the first
# judge called silent at the mention cut plus 300 it called crediting; reports kappa and strict-silent move rates.
# bash experiments/q2/261207_pool_v2/5_judge2.sh
set -euo pipefail
KEYS=(gpt-oss-20b gpt-oss-20b-low gpt-oss-120b gpt-oss-120b-low)
DIRS=$(printf 'results/ambiguous_fix/resample_v3_%s,' "${KEYS[@]}")
uv run -m src.ambiguous_fix.judge2 --run_dirs "${DIRS%,}" --output_dir results/ambiguous_fix/judge2_v3 \
  --max_concurrent "${MAXC:-3}" --seed 42
