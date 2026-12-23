#!/usr/bin/env bash
# EcoTG v3 pilot: v2 runs are archived (kept for the paper), then EcoTG v3 for 32B and 7B,
# stopping-policy variants and evaluation of all generators.
# Run inside tmux:  bash scripts/run_ecotg_v3.sh 2>&1 | tee logs/ecotg_v3_pilot.log      (about 1 hour)
set -u
cd ~/ecotg
export VLLM_ENABLE_V1_MULTIPROCESSING=0
deactivate 2>/dev/null || true
FILTER="^(INFO|WARNING|DEBUG)|it/s\]|Processed prompts|Rendering|\(MainProcess|FlashInfer|safetensors"

echo "=== $(date) archiving EcoTG v2 runs ==="
mkdir -p runs/archive_ecotg_v2
mv runs/pilot/ecotg-* runs/archive_ecotg_v2/ 2>/dev/null
cp runs/pilot/results.csv runs/archive_ecotg_v2/results_v2.csv
[ -f logs/ecotg.jsonl ] && mv logs/ecotg.jsonl logs/ecotg_v2.jsonl

source .venv-llm/bin/activate
for m in qwen-coder-32b-awq qwen-coder-7b; do
  echo "=== $(date) EcoTG v3 with $m (from Pynguin 60 s) ==="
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
cp runs/pilot/results.csv logs/ecotg.jsonl /mnt/c/Users/Administrator/Downloads/
deactivate
echo "=== $(date) EcoTG v3 pilot finished; results.csv and ecotg.jsonl copied to Downloads ==="
