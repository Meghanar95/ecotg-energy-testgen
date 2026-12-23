#!/usr/bin/env bash
# Reproduce every number, table and figure of the paper from the result files (CPU only, about 3 minutes).
#   pip install -r requirements-analysis.txt && bash analysis/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
rm -rf work && mkdir -p work/ctrl
cp data/s1/results_s1_300.csv work/s1.csv
cp data/s1/results_coverup_300.csv work/cf.csv
python analysis/extract_ecotg.py logs/ecotg.jsonl > work/eco_s1.jsonl
cp data/s1/controls/results_ctrl_mf1.csv work/ctrl/mf1.csv
cp data/s1/controls/results_ctrl_cf1.csv work/ctrl/cf1.csv
cp data/s1/controls/results_ctrl_nopyn.csv work/ctrl/nopyn.csv
cp data/s1/controls/results_rep1.csv work/ctrl/rep1.csv
cp data/s1/controls/results_rep2.csv work/ctrl/rep2.csv
cp data/s1/xfail_counts_300.csv work/ctrl/xfail300.csv
cd work
python ../analysis/stats.py --coverup cf.csv > stats_out.txt       # RQ1-RQ3, Tables 4-8, Holm over the main tests
python ../analysis/ctrl_stats.py > ctrl_out.txt                    # Table 9, repeated runs, xfail counts, Holm over all 38
python ../analysis/router_analysis.py ../data/router/probe.jsonl > router_out.txt   # Section 5.6 (RQ4)
python ../analysis/make_fig1.py numbers.json fig3_energy_quality.png         # Fig. 3
python ../analysis/make_fig0.py                                   # Fig. 1 (fig0_workflow.png)
echo "Done: see work/numbers.json, work/*_out.txt and the figures in work/"
