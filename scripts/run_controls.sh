#!/usr/bin/env bash
# Reviewer controls for the EcoTG paper (21 Dec 2026). Run inside tmux:
#   bash scripts/run_controls.sh 2>&1 | tee logs/controls.log        Restartable: finished functions are skipped.
# A) MF-1R and CF-1R: feedback baselines capped at ONE round (120 S1 functions)
# B) EcoTG residual round WITHOUT Pynguin (base = G4 suite only, 1 round) (120 S1 functions)
# C) Repeat runs: rep1 and rep2 of Pynguin, G4, EcoTG (3 rounds) and MF on 32 S1 functions (8 per band)
# D) Evaluation of everything new + xfail counts for the existing S1 suites. Results go to Downloads.
set -u
cd ~/ecotg
export VLLM_ENABLE_V1_MULTIPROCESSING=0
deactivate 2>/dev/null || true
FILTER="^(INFO|WARNING|DEBUG)|it/s\]|Processed prompts|Rendering|\(MainProcess|FlashInfer|safetensors"
M=qwen-coder-32b-awq
DL=/mnt/c/Users/Administrator/Downloads

source .venv-llm/bin/activate
echo "=== $(date) A1) MF-1R ==="
python scripts/gen.py --split s1 --gen mutgen --model $M --feedback 1 --rep 0 --subset 120 2>&1 | grep --line-buffered -vE "$FILTER"
echo "=== $(date) A2) CF-1R ==="
python scripts/gen.py --split s1 --gen coverup --model $M --feedback 1 --rep 0 --subset 120 2>&1 | grep --line-buffered -vE "$FILTER"
echo "=== $(date) B) EcoTG round on the LLM-only suite (tag 4, 1 round) ==="
python scripts/gen.py --split s1 --gen ecotg --tag 4 --model $M --base $M --rounds 1 --rep 0 --subset 120 2>&1 | grep --line-buffered -vE "$FILTER"
deactivate

for R in 1 2; do
  source .venv-eval310/bin/activate
  echo "=== $(date) C) rep$R Pynguin ==="
  python scripts/gen.py --split s1 --gen pynguin --budget 60 --rep $R --subset 32
  deactivate
  source .venv-llm/bin/activate
  echo "=== $(date) C) rep$R G4 ==="
  python scripts/gen.py --split s1 --gen llm --model $M --rep $R --subset 32 2>&1 | grep --line-buffered -vE "$FILTER"
  echo "=== $(date) C) rep$R EcoTG v5 ==="
  python scripts/gen.py --split s1 --gen ecotg --tag 5 --model $M --base $M --base2 pynguin60 --rounds 3 --rep $R --subset 32 2>&1 | grep --line-buffered -vE "$FILTER"
  echo "=== $(date) C) rep$R MF ==="
  python scripts/gen.py --split s1 --gen mutgen --model $M --rep $R --subset 32 2>&1 | grep --line-buffered -vE "$FILTER"
  deactivate
done

source .venv-eval310/bin/activate
echo "=== $(date) D) variants ==="
python scripts/ecotg_variants.py --split s1 --model $M --tag 4 --rep 0
for R in 1 2; do python scripts/ecotg_variants.py --split s1 --model $M --tag 5 --rep $R; done
# keep only the variants that are analysed (saves Cosmic Ray time)
rm -rf runs/s1/ecotg4-$M-{k0,k2,k3,stopfail,lam0.5,lam1,lam2}
for R in 1 2; do rm -rf runs/s1/ecotg5-$M-{k2,stopfail,lam0.5,lam1,lam2}/rep$R; done
echo "=== $(date) D) evaluation ==="
python scripts/evaluate.py --split s1 --workers 32 --only mutgen-$M-f1 --out results_ctrl_mf1.csv
python scripts/evaluate.py --split s1 --workers 32 --only coverup-$M-f1 --out results_ctrl_cf1.csv
python scripts/evaluate.py --split s1 --workers 32 --only ecotg4-$M-k1 --out results_ctrl_nopyn.csv
for R in 1 2; do python scripts/evaluate.py --split s1 --workers 32 --rep $R --out results_rep$R.csv; done
python scripts/count_xfail.py --split s1 > runs/s1/xfail_counts.csv
for f in results_ctrl_mf1 results_ctrl_cf1 results_ctrl_nopyn results_rep1 results_rep2 xfail_counts; do cp runs/s1/$f.csv $DL/; done
grep '"split": "s1"' logs/ecotg.jsonl > $DL/ecotg_s1_all.jsonl
deactivate
echo "=== $(date) CONTROLS FINISHED: results_ctrl_*.csv, results_rep*.csv, xfail_counts.csv, ecotg_s1_all.jsonl in Downloads ==="
