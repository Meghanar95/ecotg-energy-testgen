#!/usr/bin/env bash
# Router training data (router split only, never the test subjects):
#   A) Pynguin 60 s on the first 100 router functions
#   B) from each Pynguin state, ONE residual round with 7B and, separately, ONE with 32B
# Run inside tmux:  bash scripts/run_router_data.sh 2>&1 | tee logs/router_data.log     (about 5-6 hours)
set -u
cd ~/ecotg
export VLLM_ENABLE_V1_MULTIPROCESSING=0
conda deactivate 2>/dev/null || true
deactivate 2>/dev/null || true
FILTER="^(INFO|WARNING|DEBUG)|it/s\]|Processed prompts|Rendering|\(MainProcess|FlashInfer|safetensors"
N=100

echo "=== $(date) A) Pynguin on $N router functions ==="
source .venv-eval310/bin/activate
python scripts/gen.py --split router --gen pynguin --budget 60 --rep 0 --limit $N
deactivate

source .venv-llm/bin/activate
for m in qwen-coder-7b qwen-coder-32b-awq; do
  echo "=== $(date) B) residual round with $m ==="
  python scripts/gen.py --split router --gen probe --model "$m" --base pynguin60 --rep 0 --limit $N 2>&1 \
    | grep --line-buffered -vE "$FILTER"
done
deactivate
echo "=== $(date) router data finished: $(wc -l < logs/probe.jsonl) probe records in logs/probe.jsonl ==="
