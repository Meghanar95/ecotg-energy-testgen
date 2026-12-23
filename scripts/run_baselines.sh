#!/usr/bin/env bash
# Pilot of baselines G5-G7 on the 10 pilot functions, then evaluation of all generators.
# Run inside tmux:  bash scripts/run_baselines.sh 2>&1 | tee logs/baselines_pilot.log
set -u
cd ~/ecotg
export VLLM_ENABLE_V1_MULTIPROCESSING=0
conda deactivate 2>/dev/null || true
deactivate 2>/dev/null || true
FILTER="^(INFO|WARNING|DEBUG)|it/s\]|Processed prompts|Rendering|\(MainProcess|FlashInfer|safetensors"

source .venv-llm/bin/activate
echo "=== $(date) G5 hybrid (Pynguin 60 s + 7B on uncovered lines) ==="
python scripts/gen.py --split pilot --gen hybrid --model qwen-coder-7b --budget 60 --rep 0 2>&1 \
  | grep --line-buffered -vE "$FILTER"
echo "=== $(date) G6 coverup (32B, uncovered lines/branches) ==="
python scripts/gen.py --split pilot --gen coverup --model qwen-coder-32b-awq --rep 0 2>&1 \
  | grep --line-buffered -vE "$FILTER"
echo "=== $(date) G7 mutgen (32B, surviving mutants) ==="
python scripts/gen.py --split pilot --gen mutgen --model qwen-coder-32b-awq --rep 0 2>&1 \
  | grep --line-buffered -vE "$FILTER"
deactivate

echo "=== $(date) Evaluation of all generators (coverage + Cosmic Ray) ==="
source .venv-eval310/bin/activate
python scripts/evaluate.py --split pilot --workers 32
deactivate
echo "=== $(date) baselines pilot finished ==="
