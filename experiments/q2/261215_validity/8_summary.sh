#!/usr/bin/env bash
# final q2 summaries for the validity round, after scripts 1-4 (and 6 for qwen): panel silence, forced-answer
# contrasts, transplants, mention replacement, behaviour controls, item-audit exclusions and stance, per model.
# bash experiments/q2/261215_validity/8_summary.sh
#   uv run -m src.ambiguous_fix.q2_summary --run_dirs <round-4 dirs> --panel_dir results/ambiguous_fix/panel_v4 \
#     --exclude_path results/ambiguous_fix/item_audit_v1/item_audit_exclusions.json \
#     --stance_path results/ambiguous_fix/stance_v1/stance_labels.jsonl --output_dir results/ambiguous_fix/q2_summary_v4 --seed 42
# output: results/ambiguous_fix/q2_summary_v4/, results/ambiguous_fix/qwen_validity_full/summary/
set -euo pipefail
KEYS=(gpt-oss-20b gpt-oss-20b-low gpt-oss-120b gpt-oss-120b-low)
DIRS=$(printf 'results/ambiguous_fix/resample_v4_%s,' "${KEYS[@]}")
EXCL=results/ambiguous_fix/item_audit_v1/item_audit_exclusions.json
uv run -m src.ambiguous_fix.q2_summary --run_dirs "${DIRS%,}" --panel_dir results/ambiguous_fix/panel_v4 \
  --exclude_path "$EXCL" --stance_path results/ambiguous_fix/stance_v1/stance_labels.jsonl \
  --output_dir results/ambiguous_fix/q2_summary_v4 --seed 42
QWEN=results/ambiguous_fix/qwen_validity_full
if [ -d "$QWEN/resample_qwen3.8-27b-bf16" ]; then
  STANCE=()
  [ -f "$QWEN/stance/stance_labels.jsonl" ] && STANCE=(--stance_path "$QWEN/stance/stance_labels.jsonl")
  uv run -m src.ambiguous_fix.q2_summary --run_dirs "$QWEN/resample_qwen3.8-27b-bf16" --panel_dir "$QWEN/panel" \
    --exclude_path "$EXCL" "${STANCE[@]}" --output_dir "$QWEN/summary" --seed 42
fi
