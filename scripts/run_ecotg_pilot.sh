#!/usr/bin/env bash
# EcoTG v2 pilot: Pynguin (reused from G1) + up to 3 residual rounds per function, each round metered,
# then stopping-policy variants and evaluation of every generator.
# Run inside tmux:  bash scripts/run_ecotg_pilot.sh 2>&1 | tee logs/ecotg_pilot.log      (about 1 hour)
set -u
cd ~/ecotg
export VLLM_ENABLE_V1_MULTIPROCESSING=0
conda deactivate 2>/dev/null || true
deactivate 2>/dev/null || true
FILTER="^(INFO|WARNING|DEBUG)|it/s\]|Processed prompts|Rendering|\(MainProcess|FlashInfer|safetensors"

source .venv-llm/bin/activate
for m in qwen-coder-32b-awq qwen-coder-7b; do
  echo "=== $(date) EcoTG residual rounds with $m (from Pynguin 60 s) ==="
  python scripts/gen.py --split pilot --gen ecotg --model "$m" --base pynguin60 --rounds 3 --rep 0 2>&1 \
    | grep --line-buffered -vE "$FILTER"
done
deactivate

source .venv-eval310/bin/activate
for m in qwen-coder-32b-awq qwen-coder-7b; do
  echo "=== $(date) stopping-policy variants for $m ==="
  python scripts/ecotg_variants.py --split pilot --model "$m"
done
echo "=== $(date) Evaluation of all generators ==="
python scripts/evaluate.py --split pilot --workers 32
deactivate
echo "=== $(date) EcoTG pilot finished ==="
