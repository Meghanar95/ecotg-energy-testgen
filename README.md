# Replication package: EcoTG, energy-aware hybrid unit test generation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25553821.svg)](https://doi.org/10.5281/zenodo.25553821)

This package reproduces every number, table and figure of the paper
"EcoTG: Energy-Aware Hybrid Unit Test Generation with Search-Based and LLM Tiers"
(Meghana R and Piyush Kumar Pareek, NMIT / VTU), submitted to the *International Journal of Advanced
Computer Science and Applications* (IJACSA). It also contains the generation harness, all prompts, all
generated tests, the raw LLM answers and the per-step energy records.

## Contents

| Folder | What it holds |
|---|---|
| `scripts/` | Generation and evaluation harness as run on the department server: `gen.py` (all generators: Pynguin G1, plain LLMs G2–G4, coverage feedback G6, mutation feedback G7, the small hybrid G5 and EcoTG, with per-step GPU+CPU energy metering), `energy.py` (NVML GPU counter, LibreHardwareMonitor CPU-package reader, idle baseline), `measure.py` (meters any command), internal mutants and residual rounds inside `gen.py`, `evaluate.py` (pytest-cov coverage and Cosmic Ray mutation score), `ecotg_variants.py` (stopping rules by truncation of the three-round run), `select_subjects.py` (ULT filter and splits), `count_xfail.py`, early helpers (`mutation.py`, `smoke_test.py`, `diagnose_ult.py`), and the `run_*.sh` batch scripts |
| `prompts/` | Every prompt, rendered from the templates in `scripts/gen.py` (see `prompts/README.md`) |
| `analysis/` | Statistics and figures: `stats.py` (RQ1–RQ3, Tables 4–8), `ctrl_stats.py` (Table 9, repeated runs, xfail counts, Holm over all 38 tests), `router_analysis.py` (Section 5.6, RQ4), `make_fig0.py` and `make_fig1.py` (Figs. 1 and 3), `run_all.sh` (runs everything) |
| `data/subjects/` | `manifest.csv`: the 810 selected ULT functions (task id, module, function, cyclomatic complexity, band, split: pilot / router / s1). No ULT code is included |
| `data/s1/` | Per-function results on the 300 held-out S1 functions: `results_s1_300.csv` (all generators and EcoTG configurations), `results_coverup_300.csv` (G6 CF), `xfail_counts_300.csv`; `controls/` holds MF-1R, CF-1R, NoPyn-1R and the two repeated runs |
| `data/pilot/`, `data/router/` | Pilot results (small models, Section 5.6) and router-set results; `probe.jsonl` is the 7B/32B residual-round study used for the cascade, oracle and classifiers |
| `logs/` | Raw run logs: `gen.jsonl` (one record per function and generator: energy, time, idle power, tokens, LLM calls), `ecotg.jsonl` (EcoTG per-round records), `probe.jsonl`, and the console logs of each batch |
| `archives/` | `runs_s1.tar.xz` and `runs_pilot_router_smoke.tar.xz`: every generated test file, raw LLM answer, pytest output and per-function energy record (`done.json`), per split, generator and function |
| `env/` | `pip freeze` and Python version of the three virtual environments, `nvidia-smi`, `lscpu`, `uname` |
| `figures/` | Figures 1 and 3 as used in the paper |
| `results/` | Expected output of `analysis/run_all.sh` (`numbers.json` and the three text reports), for comparison |

UnLeakedTestBench function sources and reference tests are not redistributed. They are needed only to
re-run generation or evaluation, not to reproduce the analysis.

## Reproducing the analysis (no GPU needed, about 3 minutes)

```bash
pip install -r requirements-analysis.txt
bash analysis/run_all.sh
```

This writes `work/numbers.json` (every value reported in the paper), `work/stats_out.txt`,
`work/ctrl_out.txt`, `work/router_out.txt` and the two figures. The bootstrap uses a fixed seed, so the output
is identical on every run.

## Re-running generation (needs an NVIDIA GPU)

Set-up used in the paper: AMD Threadripper PRO 5995WX (64 cores), NVIDIA RTX 3090 (24 GB), 125 GB RAM,
Ubuntu under WSL2 on Windows. Three virtual environments (versions in `env/`):

* `.venv-llm`: vLLM 0.35.0 and Qwen2.5-Coder-32B-Instruct-AWQ (plus 1.5B and 7B for the pilot) under `~/ecotg/models/`
* `.venv-pynguin`: Python 3.10 with Pynguin 0.48.0
* `.venv-eval310`: Python 3.10 with pytest, pytest-cov and Cosmic Ray 8.9.0

Place UnLeakedTestBench (`ULT.jsonl`) under `~/ecotg/subjects/ult/datasets/`, run
`scripts/select_subjects.py`, and then the batch scripts. The final S1 comparison is `scripts/run_s1.sh`
(first 120 functions), `scripts/run_controls.sh` and `scripts/run_rest.sh` (remaining 180). GPU energy is read
from NVML; CPU package power is read from LibreHardwareMonitor's web server on the Windows host (see
`scripts/energy.py`). Every script is restartable: finished functions are skipped.

## Mapping to the paper

| Paper item | Produced by |
|---|---|
| Tables 4–8, Fig. 3, Sections 5.1–5.3, 5.5 | `analysis/stats.py` on `data/s1/` and `logs/ecotg.jsonl` |
| Table 9, repeated runs, xfail counts, Holm over 38 tests (Section 5.4) | `analysis/ctrl_stats.py` on `data/s1/controls/` |
| Small models (Section 5.6) | `data/pilot/results_pilot.csv` (labels `qwen-coder-1.5b`, `qwen-coder-7b`, `qwen-coder-32b-awq`, `hybrid-qwen-coder-7b-p60`) |
| Cascade, oracle, classifiers (Section 5.6) | `analysis/router_analysis.py` on `data/router/probe.jsonl` |
| Fig. 1 (workflow) | `analysis/make_fig0.py` |
| Fig. 2 (residual prompt) | `prompts/4_EcoTG_residual_round.txt` |
| Earlier EcoTG pilot versions (design history, Section 5.3) | `logs/ecotg_v2.jsonl`, `logs/gen_pilot_v2.jsonl`, `archives/runs_pilot_router_smoke.tar.xz` (`runs/archive_ecotg_v2`) |

Labels in the result files: `pynguin60` = G1, `qwen-coder-32b-awq` = G4, `coverup-*` = G6 (CF),
`mutgen-*` = G7 (MF), `ecotg5-*-k0` = EcoTG-base, `-k1`/`-k2`/`-k3` = EcoTG-1R/2R/3R, `-stopfail` = EcoTG-SF,
`-lam0.5`/`-lam1`/`-lam2` = EcoTG-λ, `*-f1` = one-round controls, `ecotg4-*` = NoPyn-1R.

## Licences

Code: MIT (see `LICENSE`). Data, logs, prompts and generated tests: CC BY 4.0 (see `LICENSE-DATA`).
UnLeakedTestBench, Pynguin, Cosmic Ray, vLLM and Qwen2.5-Coder keep their own licences and are not
redistributed here.

## Citation

See `CITATION.cff`. Please cite the paper and the archived version of this package: Meghana R and Piyush Kumar Pareek, *Replication package for EcoTG*, v1.0.0, Zenodo, 2026, doi: [10.5281/zenodo.25553821](https://doi.org/10.5281/zenodo.25553821).
