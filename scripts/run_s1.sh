#!/usr/bin/env bash
# FINAL held-out comparison on S1 (never used for design): 120 functions, 30 per complexity band.
#   1) G1 Pynguin 60 s          2) G4 plain 32B           3) EcoTG v5 (Pynguin + G4 base, up to 3 metered rounds)
#   4) G7 MutGen 32B            -> variants + evaluation  -> results_s1_main.csv in Downloads   (about 12 hours)
#   5) G6 CoverUp-style 32B     -> evaluation            -> results_coverup.csv in Downloads    (about 3 more hours)
# Run inside tmux:  bash scripts/run_s1.sh 2>&1 | tee logs/s1.log        Restartable: finished functions are skipped.
set -u
cd ~/ecotg
export VLLM_ENABLE_V1_MULTIPROCESSING=0
deactivate 2>/dev/null || true
FILTER="^(INFO|WARNING|DEBUG)|it/s\]|Processed prompts|Rendering|\(MainProcess|FlashInfer|safetensors"
N=120
M=qwen-coder-32b-awq
DL=/mnt/c/Users/Administrator/Downloads

source .venv-eval310/bin/activate
echo "=== $(date) 1) Pynguin 60 s on S1 ($N functions) ==="
python scripts/gen.py --split s1 --gen pynguin --budget 60 --rep 0 --subset $N
deactivate

source .venv-llm/bin/activate
echo "=== $(date) 2) G4 plain 32B ==="
python scripts/gen.py --split s1 --gen llm --model $M --rep 0 --subset $N 2>&1 | grep --line-buffered -vE "$FILTER"
echo "=== $(date) 3) EcoTG v5 ==="
python scripts/gen.py --split s1 --gen ecotg --tag 5 --model $M --base $M --base2 pynguin60 --rounds 3 --rep 0 --subset $N 2>&1 \
  | grep --line-buffered -vE "$FILTER"
echo "=== $(date) 4) G7 MutGen 32B ==="
python scripts/gen.py --split s1 --gen mutgen --model $M --rep 0 --subset $N 2>&1 | grep --line-buffered -vE "$FILTER"
deactivate

source .venv-eval310/bin/activate
echo "=== $(date) variants and evaluation (main) ==="
python scripts/ecotg_variants.py --split s1 --model $M --tag 5
python scripts/evaluate.py --split s1 --workers 32
cp runs/s1/results.csv $DL/results_s1_main.csv
grep '"split": "s1"' logs/ecotg.jsonl > $DL/ecotg_s1.jsonl
deactivate
echo "=== $(date) MAIN RESULTS READY: results_s1_main.csv and ecotg_s1.jsonl in Downloads ==="

source .venv-llm/bin/activate
echo "=== $(date) 5) G6 CoverUp-style 32B ==="
python scripts/gen.py --split s1 --gen coverup --model $M --rep 0 --subset $N 2>&1 | grep --line-buffered -vE "$FILTER"
deactivate
source .venv-eval310/bin/activate
python scripts/evaluate.py --split s1 --workers 32 --only coverup-
cp runs/s1/results_coverup.csv $DL/results_coverup.csv
deactivate
echo "=== $(date) S1 run finished; results_coverup.csv in Downloads ==="
