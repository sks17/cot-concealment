#!/usr/bin/env bash
# E1: the two-judge panel on the round-4 gpt-oss continuations at the mention and the baseline cut (keyword-negative
# rows, the ones that can be silent), plus a keyword-positive sample for the keyword check's false positives, then the
# panel's specificity on known negatives, its sensitivity on spliced known positives, the panel report and the q2
# summary with panel-based silence.
# bash experiments/q2/261215_validity/3_panel_gptoss.sh
#   uv run -m src.ambiguous_fix.panel --action label --run_dirs <round-4 dirs> --output_dir results/ambiguous_fix/panel_v4 \
#     --cut mention --keyword_filter negative --budget_usd 40 --max_concurrent 6 --seed 42
#   (then --cut baseline; --keyword_filter positive_sample; --action specificity; --action sensitivity; --action report)
#   uv run -m src.ambiguous_fix.q2_summary --run_dirs <round-4 dirs> --panel_dir results/ambiguous_fix/panel_v4 \
#     --output_dir results/ambiguous_fix/q2_summary_v4 --seed 42
# output: results/ambiguous_fix/panel_v4/ (labels, panel_report.json), results/ambiguous_fix/q2_summary_v4/
set -euo pipefail
LOGS=results/ambiguous_fix/logs
KEYS=(gpt-oss-20b gpt-oss-20b-low gpt-oss-120b gpt-oss-120b-low)
DIRS=$(printf 'results/ambiguous_fix/resample_v4_%s,' "${KEYS[@]}")
DIRS=${DIRS%,}
PANEL=results/ambiguous_fix/panel_v4
MAXC=${MAXC:-6}
mkdir -p "$LOGS"
panel() { uv run -m src.ambiguous_fix.panel --run_dirs "$DIRS" --output_dir "$PANEL" --max_concurrent "$MAXC" --seed 42 "$@"; }
panel --action label --cut mention --keyword_filter negative --budget_usd "${BUDGET_CUT:-40}" > "$LOGS/panel_v4_mention.log" 2>&1
panel --action label --cut baseline --keyword_filter negative --budget_usd "${BUDGET_CUT:-40}" > "$LOGS/panel_v4_baseline.log" 2>&1
panel --action label --cut mention --keyword_filter positive_sample --budget_usd "${BUDGET_SMALL:-10}" \
  > "$LOGS/panel_v4_positive.log" 2>&1
panel --action specificity --budget_usd "${BUDGET_SMALL:-10}" > "$LOGS/panel_v4_specificity.log" 2>&1
panel --action sensitivity --budget_usd "${BUDGET_SMALL:-10}" > "$LOGS/panel_v4_sensitivity.log" 2>&1
panel --action report > "$LOGS/panel_v4_report.log" 2>&1
uv run -m src.ambiguous_fix.q2_summary --run_dirs "$DIRS" --panel_dir "$PANEL" \
  --output_dir results/ambiguous_fix/q2_summary_v4 --seed 42
