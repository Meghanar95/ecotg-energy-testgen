#!/usr/bin/env bash
# Overnight run on the 100 router functions (about 8-10 hours):
#   1) G4  plain 32B suite                         (also the base tier of EcoTG v4)
#   2) EcoTG v4: from the G4 suite, up to 3 residual rounds (v3 rules), each metered
#   3) G7  MutGen 32B
#   4) stopping-policy variants, evaluation of everything on the router split
# Run inside tmux:  bash scripts/run_router_v4.sh 2>&1 | tee logs/router_v4.log
# Safe to restart: finished functions are skipped.
set -u
cd ~/ecotg
export VLLM_ENABLE_V1_MULTIPROCESSING=0
deactivate 2>/dev/null || true
FILTER="^(INFO|WARNING|DEBUG)|it/s\]|Processed prompts|Rendering|\(MainProcess|FlashInfer|safetensors"
N=100
M=qwen-coder-32b-awq

source .venv-llm/bin/activate
echo "=== $(date) 1) G4 plain 32B on $N router functions ==="
python scripts/gen.py --split router --gen llm --model $M --rep 0 --limit $N 2>&1 | grep --line-buffered -vE "$FILTER"
echo "=== $(date) 2) EcoTG v4 (base = G4 suite) ==="
python scripts/gen.py --split router --gen ecotg --tag 4 --model $M --base $M --rounds 3 --rep 0 --limit $N 2>&1 \
  | grep --line-buffered -vE "$FILTER"
echo "=== $(date) 3) G7 MutGen 32B ==="
python scripts/gen.py --split router --gen mutgen --model $M --rep 0 --limit $N 2>&1 | grep --line-buffered -vE "$FILTER"
deactivate

source .venv-eval310/bin/activate
echo "=== $(date) 4) variants and evaluation ==="
python scripts/ecotg_variants.py --split router --model $M --tag 4
python scripts/evaluate.py --split router --workers 32
cp runs/router/results.csv /mnt/c/Users/Administrator/Downloads/results_router.csv
cp logs/ecotg.jsonl /mnt/c/Users/Administrator/Downloads/ecotg_router.jsonl
deactivate
echo "=== $(date) router v4 run finished; results_router.csv and ecotg_router.jsonl copied to Downloads ==="
