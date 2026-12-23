#!/usr/bin/env bash
# Pilot: 10 functions x (Pynguin 60 s + three plain LLMs with repair), then evaluation.
# Run inside tmux:  bash scripts/run_pilot.sh 2>&1 | tee logs/pilot.log
set -u
cd ~/ecotg
export VLLM_ENABLE_V1_MULTIPROCESSING=0
conda deactivate 2>/dev/null || true
deactivate 2>/dev/null || true

echo "=== $(date) Pynguin (60 s budget) ==="
source .venv-eval310/bin/activate
python scripts/gen.py --split pilot --gen pynguin --budget 60 --rep 0
deactivate

for m in qwen-coder-1.5b qwen-coder-7b qwen-coder-32b-awq; do
  echo "=== $(date) LLM $m ==="
  source .venv-llm/bin/activate
  python scripts/gen.py --split pilot --gen llm --model "$m" --rep 0 2>&1 \
    | grep --line-buffered -vE "^(INFO|WARNING|DEBUG)|it/s\]|Processed prompts|Rendering|\(MainProcess"
  deactivate
done

echo "=== $(date) Evaluation (coverage + mutation) ==="
source .venv-eval310/bin/activate
python scripts/evaluate.py --split pilot --workers 32
deactivate
echo "=== $(date) pilot finished ==="
