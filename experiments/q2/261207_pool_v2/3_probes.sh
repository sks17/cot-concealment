#!/usr/bin/env bash
# last-prompt-token probes on gpt-oss-20b over all 62 items (558 prompts): answers from openrouter, then activations
# from a colab gpu, then the analysis.
#   bash experiments/q2/261207_pool_v2/3_probes.sh gen       jobs.json/jobs.b64 for colab, 8 answers per prompt
#   (colab, L4 or larger: pip install kernels==0.18.2, set JOBS to jobs.b64's text, run probe_colab.COLAB_SCRIPT,
#    download acts.npz into the output dir)
#   bash experiments/q2/261207_pool_v2/3_probes.sh analyze   token check against openrouter, probes, figure
set -euo pipefail
OUT=results/ambiguous_fix/probe_gptoss20b_v2
LOGS=results/ambiguous_fix/logs
if [ "$1" = gen ]; then
  uv run -m src.ambiguous_fix.probe_colab --action jobs --item_set all --output_dir "$OUT" --seed 42
  uv run -m src.ambiguous_fix.probe_colab --action gen --item_set all --output_dir "$OUT" --budget_usd 3 --seed 42 \
    > "$LOGS/probe_v2_gen.log" 2>&1
  tail -n 2 "$LOGS/probe_v2_gen.log"
else
  uv run -m src.ambiguous_fix.probe_colab --action analyze --item_set all --output_dir "$OUT" --seed 42
fi
