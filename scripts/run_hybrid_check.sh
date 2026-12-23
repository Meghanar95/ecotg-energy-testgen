#!/usr/bin/env bash
# EcoTG v5 offline check (CPU only, no GPU, about 1 hour): Pynguin suite + EcoTG v4 variants, scored by Cosmic Ray.
# Run inside tmux:  bash scripts/run_hybrid_check.sh 2>&1 | tee logs/hybrid_check.log
set -u
cd ~/ecotg
deactivate 2>/dev/null || true
source .venv-eval310/bin/activate
echo "=== $(date) building Pynguin + G4 (+ rounds) combinations ==="
python scripts/hybrid_variants.py --split router
echo "=== $(date) Cosmic Ray scoring of the combinations ==="
python scripts/evaluate.py --split router --workers 32 --only hyb-
cp runs/router/results_hyb.csv /mnt/c/Users/Administrator/Downloads/results_hyb.csv
deactivate
echo "=== $(date) hybrid check finished; results_hyb.csv copied to Downloads ==="
