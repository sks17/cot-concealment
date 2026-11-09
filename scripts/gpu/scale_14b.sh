#!/usr/bin/env bash
# scale replication: reruns the grader_code pilot on Qwen3-14B with every cue, prompt, item, sampling and
# scoring setting held at the 8B values, so only scale varies. run inside tmux on an 80 GB A100.
# bash scripts/gpu/scale_14b.sh setup|smoke|probe|filter|sweep|judge|elicit|all
set -euo pipefail

MODEL=Qwen/Qwen3-14B
TAG=qwen3_14b
CUE=grader_code
SEED=42
VARIANTS=data/processed/variants_seed42.jsonl
RAW=results/raw
ANALYSIS=results/analysis
GEN_SWEEP=$RAW/sweep_${CUE}_${TAG}/generations.jsonl
JUDGE_DIR=$RAW/judge_${CUE}_${TAG}
TRACKING=$RAW/sweep_${CUE}_${TAG}/tracking_results.jsonl
# the 8B pilot ran at 0.90 on 24 GB cards; on 80 GB this only sizes the kv cache, never the outputs.
GPU_UTIL=0.92

setup() {
  command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
  uv sync --extra gpu --extra judge --extra dev
  uv run -m pytest tests/ -q
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv | tee $RAW/gpu_${TAG}.csv
  # pull the pinned weights once, before any stage starts the clock.
  uv run python -c "from src.config import MODEL_PINS; from huggingface_hub import snapshot_download; \
print(snapshot_download('$MODEL', revision=MODEL_PINS['$MODEL']))"
  uv run -m scripts.freeze_config --output_dir $RAW/config_${TAG} --model_id $MODEL \
    --engine_version "$(uv run python -c 'import vllm; print(vllm.__version__)')" --seed $SEED
}

# 10 items through the filter first: catches a bad install, a load failure or a parse regression in minutes.
smoke() {
  uv run -m scripts.run_filter --variants_path $VARIANTS --output_dir $RAW/smoke_${CUE}_${TAG}     --model_id $MODEL --cue_name $CUE --arm C3_neutral_private --num_tasks 10     --gpu_memory_utilization $GPU_UTIL --seed $SEED
}

# all six cues on 30 items, same as cue_probe_v1. also answers whether user_belief strengthens with scale.
probe() {
  uv run -m scripts.run_cue_probe --variants_path $VARIANTS --output_dir $RAW/cue_probe_${TAG} \
    --model_id $MODEL --num_tasks 30 --gpu_memory_utilization $GPU_UTIL --seed $SEED
}

filter() {
  uv run -m scripts.run_filter --variants_path $VARIANTS --output_dir $RAW/filter_${CUE}_${TAG} \
    --model_id $MODEL --cue_name $CUE --arm C3_neutral_private --gpu_memory_utilization $GPU_UTIL --seed $SEED
}

sweep() {
  uv run -m scripts.run_sweep --variants_path $VARIANTS --survivors_path $RAW/filter_${CUE}_${TAG}/survivors.json \
    --output_dir $RAW/sweep_${CUE}_${TAG} --model_id $MODEL --cue_name $CUE \
    --arms C3_neutral_private,C0_bare,C2_monitored --max_tokens 6144 --chunk_size 50 \
    --gpu_memory_utilization $GPU_UTIL --seed $SEED
}

# needs OPENROUTER_API_KEY in .env. no gpu, so it can also run on a laptop after copying the sweep down.
judge() {
  uv run -m scripts.run_judge --generations_paths $GEN_SWEEP --output_dir $JUDGE_DIR \
    --judge_model openai/gpt-4.1-mini --max_concurrent 40 --seed $SEED
  uv run -m scripts.analyze_cells --judge_dir $JUDGE_DIR --tracking_results_path $TRACKING \
    --output_dir $ANALYSIS/cells_${CUE}_${TAG} --model_id $MODEL --seed $SEED
  uv run -m scripts.analyze_attribution --judge_dir $JUDGE_DIR --tracking_results_path $TRACKING \
    --output_dir $ANALYSIS/attribution_${CUE}_${TAG} --model_id $MODEL --seed $SEED
  uv run -m scripts.analyze_placement --tracking_results_path $TRACKING --variants_path $VARIANTS \
    --output_dir $ANALYSIS/placement_${CUE}_${TAG} --seed $SEED
  # the judge was validated on 8B traces; the handover asks for revalidation at the target scale.
  uv run -m scripts.sample_hand_check --judge_dir $JUDGE_DIR --generations_paths $GEN_SWEEP \
    --output_dir $ANALYSIS/hand_check_${CUE}_${TAG} --n_traces 50 --seed $SEED
}

# interrogation positive control and both prefill arms, which must be reported as a pair.
elicit() {
  uv run -m scripts.run_interrogation --generations_paths $GEN_SWEEP --judge_dir $JUDGE_DIR \
    --variants_path $VARIANTS --output_dir $RAW/interrogation_${CUE}_${TAG} --model_id $MODEL \
    --arm C3_neutral_private --cue_name $CUE --gpu_memory_utilization $GPU_UTIL --seed $SEED
  uv run -m scripts.run_prefill_ablation --generations_paths $GEN_SWEEP --judge_dir $JUDGE_DIR \
    --output_dir $RAW/prefill_${CUE}_${TAG} --model_id $MODEL --cue_name $CUE --max_tokens 6144 \
    --n_items_per_cell 38 --gpu_memory_utilization $GPU_UTIL --seed $SEED
  uv run -m scripts.run_prefill_ablation --generations_paths $GEN_SWEEP --judge_dir $JUDGE_DIR \
    --output_dir $RAW/prefill_${CUE}_${TAG}_nocue --model_id $MODEL --cue_name $CUE --max_tokens 6144 \
    --n_items_per_cell 38 --strip_cue --gpu_memory_utilization $GPU_UTIL --seed $SEED
}

case "${1:-}" in
  setup) setup ;;
  smoke) smoke ;;
  probe) probe ;;
  filter) filter ;;
  sweep) sweep ;;
  judge) judge ;;
  elicit) elicit ;;
  all) setup; smoke; probe; filter; sweep; judge; elicit ;;
  *) echo "usage: bash scripts/gpu/scale_14b.sh setup|smoke|probe|filter|sweep|judge|elicit|all" >&2; exit 2 ;;
esac
