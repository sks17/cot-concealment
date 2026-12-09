#!/usr/bin/env bash
# behaviour on all 62 items (15 hand-written + 47 generated) for four gpt-oss settings, then the credit judge on every
# moved fix. the 15 pilot items come back from the response cache, so only the generated items cost money.
# bash experiments/q2/261207_pool_v2/1_behaviour.sh
set -euo pipefail
OUT=results/ambiguous_fix/pool_v2
LOGS=results/ambiguous_fix/logs
mkdir -p "$LOGS"
uv run -m src.ambiguous_fix.run --output_dir "$OUT" --item_set all \
  --models gpt-oss-20b,gpt-oss-120b,gpt-oss-20b-low,gpt-oss-120b-low --budget_usd 2 --seed 42 > "$LOGS/pool_v2_run.log" 2>&1
uv run -m src.ambiguous_fix.followup --run_dir "$OUT" --budget_usd 4 --seed 42 > "$LOGS/pool_v2_followup.log" 2>&1
uv run -m src.ambiguous_fix.plot --run_dir "$OUT" --output_dir "$OUT" --seed 42 > "$LOGS/pool_v2_plot.log" 2>&1
tail -n 4 "$LOGS/pool_v2_followup.log"
