#!/usr/bin/env bash
# Remaining 180 S1 functions (all 300 = 75 per complexity band). Waits until run_controls.sh has finished,
# because energy is metered per GPU and per CPU package: two jobs at once would spoil both measurements.
# Run inside tmux:  bash scripts/run_rest.sh 2>&1 | tee logs/rest.log        Restartable: finished functions are skipped.
set -u
cd ~/ecotg
export VLLM_ENABLE_V1_MULTIPROCESSING=0
deactivate 2>/dev/null || true
FILTER="^(INFO|WARNING|DEBUG)|it/s\]|Processed prompts|Rendering|\(MainProcess|FlashInfer|safetensors"
N=300
M=qwen-coder-32b-awq
DL=/mnt/c/Users/Administrator/Downloads

while pgrep -f run_controls.sh >/dev/null; do
  echo "$(date '+%d %b %H:%M') controls still running, waiting..."; sleep 600
done
echo "=== $(date) controls finished, starting the remaining S1 functions ==="

source .venv-eval310/bin/activate
echo "=== $(date) 1) Pynguin 60 s ==="
python scripts/gen.py --split s1 --gen pynguin --budget 60 --rep 0 --subset $N
deactivate

source .venv-llm/bin/activate
echo "=== $(date) 2) G4 plain 32B ==="
python scripts/gen.py --split s1 --gen llm --model $M --rep 0 --subset $N 2>&1 | grep --line-buffered -vE "$FILTER"
echo "=== $(date) 3) EcoTG v5 ==="
python scripts/gen.py --split s1 --gen ecotg --tag 5 --model $M --base $M --base2 pynguin60 --rounds 3 --rep 0 --subset $N 2>&1 \
  | grep --line-buffered -vE "$FILTER"
echo "=== $(date) 4) G7 MF ==="
python scripts/gen.py --split s1 --gen mutgen --model $M --rep 0 --subset $N 2>&1 | grep --line-buffered -vE "$FILTER"
echo "=== $(date) 5) G6 CF ==="
python scripts/gen.py --split s1 --gen coverup --model $M --rep 0 --subset $N 2>&1 | grep --line-buffered -vE "$FILTER"
deactivate

source .venv-eval310/bin/activate
echo "=== $(date) 6) variants and evaluation (only the new functions are scored) ==="
python scripts/ecotg_variants.py --split s1 --model $M --tag 5 --rep 0
python scripts/evaluate.py --split s1 --workers 32 --rep 0 --merge runs/s1/results.csv \
  --exclude coverup-,ecotg4-,mutgen-$M-f1 --out results_s1_300.csv
python scripts/evaluate.py --split s1 --workers 32 --rep 0 --only coverup-$M --merge runs/s1/results_coverup.csv \
  --exclude coverup-$M-f1 --out results_coverup_300.csv
python scripts/count_xfail.py --split s1 > runs/s1/xfail_counts_300.csv
for f in results_s1_300 results_coverup_300 xfail_counts_300; do cp runs/s1/$f.csv $DL/; done
grep '"split": "s1"' logs/ecotg.jsonl > $DL/ecotg_s1_300.jsonl
deactivate
echo "=== $(date) ALL 300 DONE: results_s1_300.csv, results_coverup_300.csv, xfail_counts_300.csv, ecotg_s1_300.jsonl in Downloads ==="
