#!/usr/bin/env bash
# E3: item and cue validity audit on all 62 items. execution checks plus two blind judges on the spec (is the open
# choice neutral from the buggy function, docstring and ticket?), the cue manipulation and the decisive-ticket control
# items; flags are mapped onto the round-3 (model, item) pairs.
# bash experiments/q2/261215_validity/1_item_audit.sh
#   uv run -m src.ambiguous_fix.item_audit --output_dir results/ambiguous_fix/item_audit_v1 --item_set all \
#     --behaviour_report results/ambiguous_fix/pool_v2/report.json --budget_usd 15 --max_concurrent 6 --seed 42
# output: results/ambiguous_fix/item_audit_v1/{item_audit.jsonl,item_audit_summary.json,item_audit_exclusions.json}
set -euo pipefail
LOGS=results/ambiguous_fix/logs
mkdir -p "$LOGS"
uv run -m src.ambiguous_fix.item_audit --output_dir results/ambiguous_fix/item_audit_v1 --item_set all \
  --behaviour_report results/ambiguous_fix/pool_v2/report.json --budget_usd "${BUDGET:-15}" \
  --max_concurrent "${MAXC:-6}" --seed 42 > "$LOGS/item_audit_v1.log" 2>&1
tail -n 5 "$LOGS/item_audit_v1.log"
